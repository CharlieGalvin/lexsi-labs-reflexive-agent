# Presentations

**[ReAgent_team_demo.pptx](ReAgent_team_demo.pptx)**: an 11-slide, 15-minute walkthrough of ReAgent for a
technical audience, with speaker notes on every slide.

1. Title
2. The problem: 14.5% task success; 95% of conversations hallucinate; a careful prompt doesn't help
3. The self-healing loop (detect, fix, retrain, gate)
4. Results: test success 14.5% → 51.5% → 60.0%, against GPT-4.1 at 61.5%
5. Safety: made-up tool calls 95% → 10%, 15× fewer unconsented changes, no loss of general capability
6. Before and after: the held-out office-chair return (paper, Appendix C.1)
7. The gate judged outcomes: Cycle 1 rejected, Cycle 2 promoted autonomously
8. Reward hacking: GRPO arms G, H and H2
9. What else didn't work: detectors, the residual reasoning slips, the run-time guard
10. What this means for agent go-lives
11. Questions and links

Every figure comes from the paper ([paper/draft/main.pdf](../../paper/draft/main.pdf)).
