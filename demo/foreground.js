if (m.type === "utterance") {
  const reply = async () => {
    if (s !== active) return;
    el("draft").textContent = "Translating…";
    let result;
    try {
      const response = await google.colab.kernel.invokeFunction(
        "swara.turn", [m.pcm, m.source, m.target], {},
      );
      result = response.data["application/json"];
      if (!result) throw Error();
    } catch {
      result = { error: true };
    }
    if (s === active && s.ws.readyState === WebSocket.OPEN) {
      el("draft").textContent = "";
      s.ws.send(JSON.stringify({ uid: m.uid, ...result }));
    }
  };
  s.chain = (s.chain || Promise.resolve()).then(reply, reply);
  return;
}
