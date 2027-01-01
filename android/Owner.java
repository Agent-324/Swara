package in.swara.call;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.drawable.GradientDrawable;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.text.InputType;
import android.util.Base64;
import android.view.View;
import android.widget.*;

import java.io.*;
import java.net.URL;
import java.security.KeyStore;
import java.util.Locale;
import java.util.function.Consumer;
import javax.crypto.*;
import javax.crypto.spec.GCMParameterSpec;
import javax.net.ssl.HttpsURLConnection;
import org.json.JSONObject;

/** Owner control stays in native code. Neither the WebView nor the guest receives the owner key. */
final class Owner {
    private final Activity activity;
    private final LinearLayout panel;
    private final Consumer<String> open;
    private final SharedPreferences prefs;
    private String key;
    private int generation;

    Owner(Activity activity, LinearLayout parent, Consumer<String> open) {
        this.activity = activity;
        this.open = open;
        this.prefs = activity.getSharedPreferences("owner", 0);
        panel = new LinearLayout(activity);
        panel.setOrientation(LinearLayout.VERTICAL);
        parent.addView(panel);
    }

    private static SecretKey deviceKey() throws Exception {
        String alias = "SwaraOwner";
        KeyStore store = KeyStore.getInstance("AndroidKeyStore");
        store.load(null);
        if (store.containsAlias(alias)) return (SecretKey)store.getKey(alias, null);
        KeyGenerator generator = KeyGenerator.getInstance("AES", "AndroidKeyStore");
        generator.init(new KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_ENCRYPT |
            KeyProperties.PURPOSE_DECRYPT).setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).build());
        return generator.generateKey();
    }

    private void remember() throws Exception {
        Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
        cipher.init(Cipher.ENCRYPT_MODE, deviceKey());
        prefs.edit().putString("iv", Base64.encodeToString(cipher.getIV(), Base64.NO_WRAP))
            .putString("code", Base64.encodeToString(cipher.doFinal(key.getBytes("UTF-8")), Base64.NO_WRAP)).apply();
    }

    private String saved() throws Exception {
        if (!prefs.contains("code")) return "";
        Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
        cipher.init(Cipher.DECRYPT_MODE, deviceKey(), new GCMParameterSpec(128,
            Base64.decode(prefs.getString("iv",""), Base64.NO_WRAP)));
        return new String(cipher.doFinal(Base64.decode(prefs.getString("code",""), Base64.NO_WRAP)), "UTF-8");
    }

    private void text(String value, int size) {
        TextView label = new TextView(activity);
        label.setText(value);
        label.setTextColor(0xff103c35);
        label.setTextSize(size);
        label.setPadding(0, 12, 0, 18);
        panel.addView(label);
    }

    private void button(String label, int color, Runnable action) {
        Button b = new Button(activity);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextColor(0xffffffff);
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(12 * activity.getResources().getDisplayMetrics().density);
        bg.setColor(color);
        b.setBackground(bg);
        b.setOnClickListener(v -> action.run());
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.bottomMargin = (int)(8 * activity.getResources().getDisplayMetrics().density);
        panel.addView(b, params);
    }

    void show() {
        try { key = saved(); } catch (Exception e) { key = ""; }
        if (!key.isEmpty()) panel.post(() -> request("status"));
        else button("Set up owner controls", 0xff103c35, this::pair);
    }

    private void pair() {
        panel.removeAllViews();
        text("Enter your private owner code once. Guests only need an invite.", 16);
        EditText field = new EditText(activity);
        field.setHint("Owner code");
        field.setSingleLine(true);
        field.setSaveEnabled(false);
        field.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        field.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        panel.addView(field);
        button("Connect this phone", 0xff096554, () -> {
            String code = field.getText().toString().replaceAll("[\\s-]", "").toLowerCase(Locale.ROOT);
            if (!code.matches("[0-9a-f]{24}")) { field.setError("Enter all 24 characters."); return; }
            key = code;
            field.setText("");
            request("status");
        });
    }

    private JSONObject send(String action) throws Exception {
        HttpsURLConnection conn = (HttpsURLConnection)new URL(Gateway.URL + "/control/" + action).openConnection();
        try {
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(20000);
            conn.setReadTimeout(60000);
            conn.setRequestMethod("POST");
            conn.setRequestProperty("Authorization", "Bearer " + key);
            conn.setUseCaches(false);
            int status = conn.getResponseCode();
            if (status == 403) throw new SecurityException();
            if (status != 200 && status != 503) throw new IOException();
            try (BufferedReader in = new BufferedReader(new InputStreamReader(
                    status == 200 ? conn.getInputStream() : conn.getErrorStream(), "UTF-8"))) {
                return new JSONObject(in.readLine());
            }
        } finally { conn.disconnect(); }
    }

    private void request(String action) {
        int id = ++generation;
        panel.removeAllViews();
        text(action.equals("stop") ? "Stopping Swara…" : "Checking Swara…", 20);
        new Thread(() -> {
            try {
                JSONObject reply = send(action);
                if (!prefs.contains("code")) remember();
                activity.runOnUiThread(() -> {
                    if (id == generation && panel.isAttachedToWindow()) render(reply);
                });
            } catch (Exception error) {
                activity.runOnUiThread(() -> {
                    if (id != generation || !panel.isAttachedToWindow()) return;
                    panel.removeAllViews();
                    if (error instanceof SecurityException) {
                        prefs.edit().clear().apply();
                        pair();
                        text("Code rejected. Check the private owner code.", 15);
                    } else {
                        text("Could not verify room status. Check your connection.", 17);
                        button("Check again", 0xff096554, () -> request("status"));
                        button("Stop Swara", 0xffa33232, () -> request("stop"));
                    }
                });
            }
        }).start();
    }

    private void render(JSONObject result) {
        panel.removeAllViews();
        String state = result.optString("state");
        if (state.equals("off")) {
            text("Swara is off", 26);
            if (result.has("problem")) text(result.optString("problem"), 16);
            text("One private room · Up to 30 minutes · Uses Modal credits", 15);
            button("Start Swara", 0xff096554, () -> request("start"));
            button("Forget owner code", 0xff45635b, () -> {
                prefs.edit().clear().apply();
                key = "";
                pair();
            });
            return;
        }
        int id = generation;
        boolean ready = state.equals("ready");
        text(ready ? "Your room is ready" : "Starting the voice models…", 23);
        if (ready) {
            String mine = Gateway.URL + "/#" + result.optString("owner");
            String guest = Gateway.URL + "/#" + result.optString("guest");
            if (Invite.valid(mine) && Invite.valid(guest)) {
                text("Share first, then join. Use Back to return here and stop the room.", 16);
                button("Share guest invite", 0xff103c35, () -> {
                    Intent share = new Intent(Intent.ACTION_SEND).setType("text/plain")
                        .putExtra(Intent.EXTRA_TEXT, guest);
                    activity.startActivity(Intent.createChooser(share, "Share Swara invite"));
                });
                button("Join my call", 0xff096554, () -> open.accept(mine));
            }
        }
        button("Stop Swara", 0xffa33232, () -> request("stop"));
        text(String.format(Locale.ROOT, "%d min left · Closes after 3 idle minutes\nEstimated credit at start  $%.2f",
            (result.optInt("seconds")+59)/60, result.optDouble("credit")), 14);
        panel.postDelayed(new Runnable() {
            @Override public void run() {
                if (generation != id || !panel.isAttachedToWindow()) return;
                if (activity.hasWindowFocus()) request("status");
                else panel.postDelayed(this, 3000);
            }
        }, ready ? 30000 : 4000);
    }
}
