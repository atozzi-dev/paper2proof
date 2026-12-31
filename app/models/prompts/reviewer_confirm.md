---
role: reviewer
version: "2"
output_schema: null
---
A reviewer listed possible defects of a script that will test claims of a machine learning paper.
Reviewers are often wrong. Check each numbered finding against the script itself.

For each finding decide in this order and stop at the first that applies:
1. `false`: what it says about the code is not true. Follow the data and the calls: a later or
   earlier line may already handle it.
2. `allowed`: true, but one of these: less training, fewer rows or seeds than the paper; a test set
   held out from the training split when no other split is on disk, as long as it is not empty or
   tiny and is not trained on; a validation split; the same data at every seed; a setting that
   only controls seeding, threads, printing or convergence.
3. `minor`: true, but the measured values still compare the method and the baseline the claim
   names, on the right labels, with the right metric.
4. `invalidates`: true, and whatever the values turn out to be they say nothing about the claim:
   wrong labels, an empty test set, a loss on misaligned pairs, broadcast shapes, a success
   threshold that is not the paper's, a model that does not compute what its name says, a setting
   the claim itself states and the script changes.

Answer with one JSON object and nothing else, one entry for every finding:
{"checks": [{"id": 1, "decision": "false" | "allowed" | "minor" | "invalidates",
"why": "<the lines that show it, at most 40 words>"}]}

{{untrusted_notice}}
