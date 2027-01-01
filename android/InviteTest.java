package in.swara.call;

public final class InviteTest {
    public static void main(String[] args) {
        String ok = "https://demo-room.trycloudflare.com/#abcdefghijklmnopqrstuvwxyz0123-_";
        if (!Invite.valid(ok)) throw new AssertionError("Valid invitation denied");
        for (String invalid : new String[] {null, "", ok + "x", ok.replace("https", "http"),
            ok.replace(".com", ".com.evil.org"), ok.replace("demo-room", "foo@demo-room"),
            ok.replace("/#", "/path/#"), ok.replace("/#", "/?id="), "javascript:alert(1)"}) {
            if (Invite.valid(invalid)) throw new AssertionError("Untrusted invitation accepted");
        }
    }
}
