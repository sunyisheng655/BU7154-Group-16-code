# AI rating check: prompt used (BU7154 Group 16, 13 Dec 2026)

**Purpose.** RQ4 asks whether a review's text agrees with its star rating. VADER is a word-list method and can misread short, sarcastic or mixed reviews. An independent AI rater (Claude, Anthropic) labelled 200 reviews **without seeing the star rating**. We then compared:
- the AI label with the real star rating;
- VADER with the AI label.

**Sample.**
- 50 reviews per sub-category: the first 50 kept reviews of each pilot file. These are the rows the team also read by hand.
- 200 reviews in total, shuffled across sub-categories (`random_state = 16`).
- Input columns: `review_row`, `title`, `text`. There is no rating, vote count or product type.

**Prompt given to the rater (verbatim instructions):**

> You will rate 200 Amazon product reviews. For each review you see only an id, the review title and the review text. You do NOT see the star rating. Judge only from the words.
> For each review return:
> 1. `ai_sentiment`: positive / negative / mixed / neutral. Mixed means clear praise and clear criticism. Neutral means no evaluation, e.g. a question or a pure description.
> 2. `ai_star`: the star rating (1–5) you think the writer gave, judging only from the text.
> 3. `ai_confidence`: high / medium / low.
> 4. `ai_note`: at most 12 words, only when something is unusual. Examples: sarcasm, a complaint about the seller or delivery rather than the product, an update after a failure, a review that is not about the product.
> Judge each review on its own. Do not try to balance the labels.

**Output.** `ai_check/ai_labels.csv`: `review_row` plus the four labels. Review text is not stored in the repository.

**Stage 2 (rating revealed).** Only for reviews where the AI star and the real star are at least 3 apart, a team member reads the review together with its real rating. They record a likely reason, for example:
- wrong star clicked;
- sarcasm;
- complaint about the seller or delivery;
- later update;
- mixed review.

The result goes in `ai_check/mismatch_reasons.csv`.

**Limits.**
- One AI rater with no human gold standard for all 200 reviews. The team's pilot notes give a partial check.
- The AI rater can also misread reviews.
- A mismatch is **not** proof that the reviewer was dishonest.
