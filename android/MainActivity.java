package in.swara.call;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputType;
import android.view.View;
import android.view.WindowManager;
import android.webkit.*;
import android.widget.*;

import java.io.ByteArrayInputStream;
import java.io.IOException;

public final class MainActivity extends Activity {
    private static final int INK = 0xff103c35, GREEN = 0xff096554;
    private WebView call;
    private PermissionRequest pending;
    private String origin;
    private boolean foreground;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(INK);
        getWindow().setNavigationBarColor(INK);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
        String shared = Intent.ACTION_SEND.equals(getIntent().getAction())
            ? getIntent().getStringExtra(Intent.EXTRA_TEXT) : null;
        showInvite(shared);
    }

    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }

    private void label(LinearLayout panel, String value, int size, boolean bold) {
        TextView text = new TextView(this);
        text.setText(value);
        text.setTextColor(INK);
        text.setTextSize(size);
        if (bold) text.setTypeface(Typeface.DEFAULT_BOLD);
        text.setPadding(0, dp(10), 0, dp(10));
        panel.addView(text);
    }

    private void showInvite(String shared) {
        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(0xfff4f7f5);
        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setPadding(dp(24), dp(36), dp(24), dp(20));
        scroll.addView(panel);
        label(panel, "SWARA    /    LIVE TRANSLATION", 13, true);
        new Owner(this, panel, this::openRoom).show();
        label(panel, "Join with an invite", 23, true);
        EditText link = new EditText(this);
        link.setHint("Paste your private invite");
        link.setSingleLine(true);
        link.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        link.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        link.setSaveEnabled(false);
        if (shared != null && Invite.valid(shared.trim())) link.setText(shared.trim());
        panel.addView(link);
        Button join = new Button(this);
        join.setText("Continue");
        join.setAllCaps(false);
        join.setTextColor(0xffffffff);
        GradientDrawable background = new GradientDrawable();
        background.setColor(GREEN);
        background.setCornerRadius(dp(12));
        join.setBackground(background);
        panel.addView(join);
        label(panel, "Only use a link from a host you trust. Choose your language and approve voice sharing on the next screen.", 15, false);
        label(panel, "Use headphones and keep Swara open during your call. Leaving the app ends your connection.", 15, false);
        join.setOnClickListener(v -> {
            String value = link.getText().toString().trim();
            if (!Invite.valid(value)) {
                link.setError("Use the full HTTPS invite from Copy invite in Swara.");
                return;
            }
            link.setText("");
            openRoom(value);
        });
        setContentView(scroll);
    }

    // Render only the call page and microphone worklet shipped with this APK.
    // The invitation selects the WebSocket origin, never executable content.
    private void openRoom(String link) {
        final String site = link.substring(0, link.indexOf("/#"));
        origin = site;
        WebView view = new WebView(this);
        call = view;
        view.setKeepScreenOn(true);
        WebSettings settings = view.getSettings();
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setCacheMode(WebSettings.LOAD_NO_CACHE);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        settings.setJavaScriptEnabled(true);
        CookieManager.getInstance().setAcceptCookie(false);
        view.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest request) {
                return true;
            }
            @Override public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest request) {
                Uri url = request.getUrl();
                if (site.equals(url.getScheme() + "://" + url.getAuthority()) && "GET".equals(request.getMethod())) {
                    try {
                        if (request.isForMainFrame() && "/".equals(url.getPath()))
                            return new WebResourceResponse("text/html","UTF-8",getAssets().open(
                                site.equals(Gateway.URL) ? "phone.html" : "join.html"));
                        if ("/mic.js".equals(url.getPath()))
                            return new WebResourceResponse("application/javascript","UTF-8",getAssets().open("mic.js"));
                    } catch (IOException ignored) { /* fail closed */ }
                }
                return new WebResourceResponse("text/plain", "UTF-8", 403, "Blocked", null,
                    new ByteArrayInputStream(new byte[0]));
            }
        });
        view.setWebChromeClient(new WebChromeClient() {
            @Override public void onPermissionRequest(PermissionRequest r) {
                if (!allowed(r, view) || pending != null) { r.deny(); return; }
                if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    r.grant(new String[]{PermissionRequest.RESOURCE_AUDIO_CAPTURE});
                } else {
                    pending = r;
                    requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 7);
                }
            }
            @Override public void onPermissionRequestCanceled(PermissionRequest r) {
                if (pending == r) pending = null;
            }
        });
        setContentView(view);
        view.loadUrl(link);
    }

    private boolean allowed(PermissionRequest r, WebView view) {
        Uri url = r.getOrigin();
        return foreground && view != null && call == view && origin.equals(url.getScheme() + "://" + url.getAuthority())
            && r.getResources().length == 1 && PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(r.getResources()[0]);
    }

    @Override public void onRequestPermissionsResult(int code, String[] names, int[] results) {
        super.onRequestPermissionsResult(code, names, results);
        if (code != 7 || pending == null) return;
        PermissionRequest r = pending;
        pending = null;
        if (allowed(r, call) && results.length == 1 && results[0] == PackageManager.PERMISSION_GRANTED)
            r.grant(new String[]{PermissionRequest.RESOURCE_AUDIO_CAPTURE});
        else r.deny();
    }

    private void disconnect() {
        if (pending != null) { pending.deny(); pending = null; }
        WebView old = call;
        call = null;
        origin = null;
        showInvite(null);
        old.stopLoading();
        old.destroy();
    }

    @Override public void onStart() { super.onStart(); foreground = true; }
    @Override public void onStop() {
        foreground = false;
        if (call != null) disconnect();
        super.onStop();
    }
    @Override public void onBackPressed() {
        if (call != null) disconnect();
        else super.onBackPressed();
    }
}
