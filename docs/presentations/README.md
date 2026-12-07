# Presentations

**[ReAgent_team_demo.pptx](ReAgent_team_demo.pptx)**: a 16-slide, 20-minute walkthrough of ReAgent for a
technical audience, with speaker notes on every slide. The same notes, as a script you can
read or print, are in [SPEAKER_NOTES.md](SPEAKER_NOTES.md).

1. Title
2. The problem: 14.5% task success; 95% of conversations hallucinate; a careful prompt doesn't help
3. The testbed: τ²-bench (domains, success criterion, frozen splits)
4. The self-healing loop (detect, fix, retrain, gate)
5. Student and teacher: the 12-candidate teacher screen and why GLM-5.3-Flash
6. SFT: training only on verified conversations (QLoRA recipe)
7. Results: test success 14.5% → 51.5% → 60.0%, against GPT-4.1 at 61.5%
8. Safety: made-up tool calls 95% → 10%, 15× fewer unconsented changes, no loss of general capability
9. Before and after: the held-out office-chair return (paper, Appendix C.1)
10. The gate judged outcomes: Cycle 1 rejected, Cycle 2 promoted autonomously
11. GRPO: method and the three reward designs
12. Reward hacking: GRPO arms G, H and H2
13. Stage 2: detecting made-up intent (no-yes rule, mismatch rule, hybrid judge, guard)
14. What else didn't work: detectors, the residual reasoning slips, the run-time guard
15. What this means for agent go-lives
16. Questions and links

Every figure comes from the paper ([paper/draft/main.pdf](../../paper/draft/main.pdf)) or, for the
teacher screen, [docs/experiments/TEACHER_BAKEOFF_RESULTS.md](../experiments/TEACHER_BAKEOFF_RESULTS.md).
