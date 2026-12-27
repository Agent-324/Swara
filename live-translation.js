// One conversation per local listener. Never await a translation on the ASR path.
class LiveTranslation {
  constructor(request, publish) {
    this.request = request;
    this.publish = publish;
    this.reset('');
  }
  reset(target) {
    this.target = target;
    this.previous = null;
    this.latest = null;
    this.generation = (this.generation || 0) + 1;
  }
  history() {
    return this.previous && performance.now() - this.updated < 30000 ? this.previous : null;
  }
  preparePause(text, last) {
    // Adjacent pauses can have different audio endpoints and identical words.
    // Reuse text only, never the previous speaker reference or synthesized audio.
    const previous = this.history();
    if (
      last &&
      last.generation === this.generation &&
      last.body.text === text &&
      last.body.previous === previous &&
      !last.failed
    )
      return last;
    const next = this.prepare(text, previous);
    if (next)
      next.result.then((result) => {
        next.failed = !result?.translation;
      });
    return next;
  }
  prepare(text, previous = this.history()) {
    if (!this.target || !text.trim()) return null;
    const body = { text, target: this.target, previous };
    const started = performance.now();
    const result = this.request(body).catch(() => null);
    return { body, started, result, generation: this.generation };
  }
  async finish(line, text, end, early = null, correction = false) {
    if (!this.target || !line || !text.trim()) return;
    const previous = correction ? (line.turn?.body.previous ?? null) : this.history();
    const reuse =
      early &&
      !early.failed &&
      early.generation === this.generation &&
      early.body.text === text &&
      early.body.previous === previous;
    const job = reuse ? early : this.prepare(text, previous);
    if (!correction || this.latest === line) {
      this.latest = line;
      this.previous = null;
    }
    line.turn = job;
    let output = line.querySelector('.translation');
    if (!output) {
      output = document.createElement('span');
      output.className = 'translation';
      line.append(output);
    }
    output.lang = job.body.target;
    output.textContent = 'Translating…';
    const result = await job.result;
    if (job.generation !== this.generation || job !== line.turn || !line.isConnected) {
      if (job === line.turn) output.remove();
      return;
    }
    if (!result?.translation) {
      output.textContent = 'Translation unavailable';
      return;
    }
    const { translation, context } = result;
    const now = performance.now();
    if (this.latest === line) {
      this.previous = { text, translation, target: this.target };
      this.updated = now;
    }
    output.textContent = translation;
    const detail = {
      text,
      translation,
      target: this.target,
      context,
      early: !!reuse,
      ms: Math.round(now - job.started),
      tail: end == null ? null : Math.round(now - end),
      latest: this.latest === line,
      correction,
    };
    this.publish(detail);
    return detail;
  }
}
if (typeof module !== 'undefined') module.exports = LiveTranslation;
