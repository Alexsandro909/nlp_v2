# 11: Reviewer app

**What to build:** The tool a reviewer actually opens. A local Gradio app over `assess`:
- accepts pasted text, `.txt` or `.docx`;
- refuses PDF with an explanation (PDF extraction breaks paragraph boundaries);
- shows every block in its original order, each highlighted by its Verdict (Human, Claude, ChatGPT or Inconclusive) with Confidence, or marked Not assessed in a visibly different style;
- explains Inconclusive with its reason;
- always shows the fixed disclaimer: evidence for review, not proof of authorship, and no recognition of other AI models or AI-edited text;
- runs locally only.

`.docx` reading lives behind `assess`, so it is tested there (spec: Assessor, Reviewer app).

**Blocked by:** 02, 09

**Status:** ready-for-agent

- [ ] Through `assess`: the same content as `.txt` and as `.docx` yields the same blocks and Verdicts
- [ ] Through `assess`: a PDF is refused with a clear message, and an unreadable or prose-free file gives a clear error
- [ ] The app displays Verdict, Confidence, Inconclusive reason and Not-assessed styling per block, plus the disclaimer
- [ ] The app runs locally with one command and sends nothing over the network
- [ ] The disclaimer is present in `assess` output, not just in the UI
