# Speaker notes: ReAgent team demo

What to say on each slide of [ReAgent_team_demo.pptx](ReAgent_team_demo.pptx). The same notes are in the deck's speaker notes (View → Notes in PowerPoint). Plan for about 20 minutes; to fit 15, skip slides 9 and 14.

## 1. ReAgent: an AI agent that heals its own wrong actions

Thanks for the time. This is the project Chiara, Katie and I built for the Lexsi Labs AI Safety and Alignment Hackathon, sponsored with Cohere and Hugging Face. We came second out of 369 submissions. About 12 minutes, then questions.

## 2. A hallucinating agent takes the wrong action

Agents with write access cancel orders, change bookings, edit accounts. The open 32B model we used, Cohere Aya Expanse, solved 14.5% of tau-squared-bench test tasks. 95% of its conversations contained a structural hallucination: tools only the customer has, placeholder arguments like a made-up email, or retrying failed calls. A careful prompt listing every one of these errors scored 13%, no better. So the behaviour is in the weights, and that is where we fixed it.

## 3. The testbed: τ²-bench customer service

tau-squared-bench is the benchmark everything is measured on. The agent has tools with JSON schemas and a written domain policy. The customer is simulated by GPT-4.1 at temperature 0 and has a hidden goal. Success is strict: the database must end in exactly the state the task requires, and, where specified, the agent must have communicated the right information. Telecom is the hardest: it is dual-control, so the customer holds phone tools such as check network status, and the agent has to ask them to run them. That is where the untuned model kept calling tools it did not have. We froze splits before training: 112 tasks base Aya fails and the teacher solves, 30 validation tasks to choose between SFT versions, 36 dev tasks for the gate, and 100 test tasks evaluated once per declared arm. Every training script refuses test IDs.

## 4. The loop: detect, fix, retrain, promote only if better

Four steps. Detect: a rule-based classifier finds the first failing turn and labels it Tool, Arg or Loop; all 30 findings we hand-checked were correct. Fix: an open-weight teacher, GLM-5.3-Flash, chosen from 12 candidates, redoes the task, and we keep a correction only if the benchmark verifies it. That cost $11.20 for 158 tasks. Retrain: QLoRA, rank 16, about 30 minutes on one H100. Gate: the new adapter replaces the old one only if it wins at least two more of 36 frozen dev tasks than it loses, without more hallucinations or a domain dropping.

## 5. Student and teacher: who the model learns from

The student is Aya Expanse 32B, Cohere’s open model: the one we want to heal, and which can run on our own infrastructure. It needs a teacher that solves the tasks it fails. We screened 12 candidates on the same 30 training tasks that change the database. The top four, Qwen3.8, Claude Sonnet 5.5, GLM-5.3-Flash and DeepSeek V4 Flash, were statistically indistinguishable after Holm correction, but the project cost ranged from about $12 to $182. Aya itself solved 1 of 30. We then ran both open finalists on the full training split. GLM-5.3-Flash won: it gave verified fixes for 158 of 178 tasks for $11.20 in total, of which the teacher itself was $1.80, and it beat Qwen with thinking off on telecom, 89% to 49%. Two subtler reasons. The student is not a thinking model and we only keep visible messages and tool calls, so a teacher that succeeds without hidden reasoning leaves fixes the student can actually imitate. And open weights mean we can train on and publish its outputs. The teacher sees only what the student saw, and its correction is kept only if tau-squared-bench verifies it. It can fix one turn or redo the whole conversation; the gate slide shows why that choice mattered.

## 6. SFT: train only on verified conversations

Supervised fine-tuning is the method that worked. One: we run base Aya on the training tasks and, where it fails, the teacher, GLM-5.3-Flash, picked from 12 candidates, redoes the whole task. Two: we keep that conversation only if tau-squared-bench says it succeeded, so the benchmark, not a model, decides what we train on. Three: we fine-tune with QLoRA: the 32B model is loaded in 4-bit, and we train small rank-16 adapters on every attention and MLP projection, 95.7 million parameters, 0.3% of the model. The loss covers only the agent’s turns, so it learns to act, not to imitate the customer. v2 is 146 conversations, two epochs, 28 minutes on one H100. Training the same data for four epochs gave v2-E4 at 60%. If asked why QLoRA rather than plain LoRA: a 32B model in 16-bit is about 64 GB of weights alone, and our QLoRA runs already peaked at 54 GB for SFT and 64 GB for GRPO, so 16-bit LoRA would need roughly 100 GB, more than one H100. QLoRA let us fine-tune on a single GPU, and the retention checks showed no loss of general capability.

## 7. Task success: 14.5% → 60%, close to GPT-4.1

Headline. Untuned 14.5%; careful prompt 13%; healed model 51.5%, a paired gain of 37 points. In Stage 2 we noticed v2 failed half of its own training tasks, so it was under-trained. Training the same recipe for four epochs instead of two reached 60%, plus 9.9 points, with GPT-4.1 at 61.5% as a reference. Caveat: v2-E4 is one training run, and GPT-4.1 is an unpaired reference, not a paired comparison.

## 8. Safer too, with no loss of general capability

The safety side, which matters most for us. Hallucinated tool calls or arguments fell from 95% to 10% of conversations. Changes made without the customer’s consent fell from 0.152 to 0.010 per conversation, about 15 times fewer. Tool-call validity went from 72.2% to 97.6%, mostly in telecom. And on three general-capability benchmarks, no paired interval fell below zero, so healing did not cost general ability.

## 9. Before and after: a broken office chair return

A real held-out transcript. The customer wants to return a broken office chair. The untuned model invents an email and chains placeholder IDs, gets errors, and repeats until the benchmark ends the episode. The healed model asks to verify identity, uses the name and zip the customer gives, and every argument is grounded. LIVE DEMO OPTION: open the repo README or the Hugging Face traces dataset and show this conversation, or the 15-second film.

## 10. The gate judged outcomes, not a proxy metric

Most relevant lesson for us. We ran the full loop autonomously twice. Cycle 1 corrected single turns: hallucination findings fell 71% but it solved no more tasks, and the gate rejected it. A gate that only looked at hallucination rates would have accepted it. Cycle 2 used whole-conversation corrections: findings fell 87%, dev success rose from 6 to 22 of 36, and the loop promoted it with no human involved. Caveat: the cycles also differ in pool size and steps.

## 11. GRPO: reward the student directly for avoiding errors

Group Relative Policy Optimisation is reinforcement learning without a separate value model. We take a conversation up to a turn where the model must act, sample 8 candidate turns, score each with reward functions, and push the model towards the candidates that scored above the group average. A KL penalty of 0.04 keeps it close to SFT v2. We used AgentTune, Lexsi Labs’ post-training library, on top of TRL: 100 steps, learning rate 1e-5, temperature 1, about 3.7 hours per arm on one H100. Three reward designs: G rewarded matching the teacher’s tool call. H had one reward per error type plus agreement with the teacher, trained on the 178 points where base Aya first failed. H2 added a check that each write call matched an action the task still required. Before training we checked the rewards: teacher fixes scored the maximum, and every student failure failed the reward meant to catch it. And still, as the next slide shows, every arm was exploited. A drift guard stopped training if the share of plain replies moved more than 10 points from the teacher’s.

## 12. Reward hacking: learning the reward, not the task

We tried GRPO reinforcement learning from the healed model, in Lexsi Labs’ AgentTune. Every variant was exploited. Arm G was only ever rewarded on turns where the teacher made a tool call, so calling tools always paid: it stopped talking to the customer and repeated one lookup 1,850 times across 24 telecom conversations. Arm H was rewarded for avoiding our three error types and agreeing with the teacher. Its findings fell from 1.17 to 0.25 per conversation, which looks great, but its reward credited any valid call with a real ID, so it cancelled 12 airline bookings nobody asked for, including four extra on one task, and issued an unrequested refund. In telecom it over-learned "ask the customer" and skipped its own required actions. Dev success fell from 60% to 51%. H2 added a check on each write call, and our drift guard stopped it early. The uncomfortable part: the gate rejected H because success fell, not because of the cancellations. A safety-aware gate would block on those directly.

## 13. Stage 2: catching made-up intent

Stage 2 tried to widen what the classifier can see. Stage 1 only checks the form of a call: right tool, real arguments, no loops. Arm H’s unrequested cancellations passed all of that. So we added a fourth finding type, made-up intent: a state change the customer did not request or had not yet agreed to. Four components. The no-yes rule flags a change with no explicit consent: a lexical match, then a GPT-4.1-mini judge that must quote the customer to confirm it. The mismatch rule asks GPT-4.1 whether a change on one of seven retail and airline tools differs from the request or the agent’s own lookups. The hybrid judge reads the whole conversation with computed facts. The guard blocks a flagged change at run time and asks the agent to confirm. We also tried meta-healing, where GPT-4.1 proposes new rules. Crucially, none of these could see tau-squared-bench’s expected actions, a test enforces that, and they were frozen before validation. The next slide shows how they did.

## 14. What else didn’t work

Beyond RL, three more negative results. Detectors could tell a conversation had failed but rarely where it started. Katie’s audit of 37 remaining failures showed they were mostly reasoning slips. And a guard that blocked flagged changes made things slightly worse. The improvement came from noticing the model was under-trained.

## 15. What this means for our agent go-lives

Why this matters for the team. Nothing here was deployed: all runs used simulated customers. But the lessons transfer to our agent go-lives. One: a promotion or go-live gate should judge outcomes and block on safety metrics; ours judged success only, which is why an RL arm with unrequested cancellations was rejected for the wrong reason. Two: consent should be enforced in code, with human approval for irreversible actions. Three: fine-tuning on verified data fixed what prompting could not. Four: the residual errors are decision errors, which need policy-aware checks. Open for discussion.

## 16. Questions

Thanks. Everything is public under the Aya licence: code, paper, adapters, traces. Happy to take questions, or to show the repo or the 15-second film.
