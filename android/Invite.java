package in.swara.call;

import java.util.regex.Pattern;

final class Invite {
    private static final Pattern LINK = Pattern.compile(
        "https://[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\\.trycloudflare\\.com/#[A-Za-z0-9_-]{32}");

    static boolean valid(String value) {
        return value != null && LINK.matcher(value).matches();
    }
}
