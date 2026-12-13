# Reproducibility: literature review for the label-noise hypothesis

## What was done
- Date of search and fetch: 2026-12-13, about 07:45 to 07:50 UTC.
- Tools: `WebSearch` (mode `standard`) and `WebFetch`. These are the general web tools available in this session. The `aii-web-tools` skill was not invoked, because the skill's own tools were not among the tools loaded in this session. Results therefore come from a different search engine and fetch path than the skill would use.
- No API keys or environment variables were used. The tools need none.
- No `extended` searches were run.

## Search queries, in order
1. `label noise logistic regression vs naive Bayes text classification sentiment`
2. `Ng Jordan discriminative vs generative classifiers naive Bayes logistic regression sample size`
3. `Wang Manning baselines and bigrams NBSVM naive Bayes logistic regression sentiment`
4. `Frénay Verleysen classification in the presence of label noise survey`
5. `Natarajan learning with noisy labels symmetric label noise robust loss`

All five ran in one parallel batch.

## Pages fetched, in order
1. `https://www.cs.cmu.edu/.../ng-jordan-2001.pdf`: returned unreadable binary PDF data. No content was extracted.
2. `https://ar5iv.labs.arxiv.org/html/2304.06292`: fetched and read (HTML). Used for source 2.
3. `https://arxiv.org/pdf/2104.02872`: returned unreadable binary PDF data.
4. `https://aclanthology.org/P12-2018.pdf`: returned unreadable binary PDF data.
5. `https://arxiv.org/abs/2104.02872`: fetched and read (abstract page). Used for source 3.
6. `https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html`: fetched and read (abstract). Used for source 1.
7. `https://arxiv.org/abs/1505.07634`: fetched and read (abstract). Used for source 4.

Sources 5, 6 and 7 were not fetched successfully and are cited from search snippets only. The review says so.

## Gaps
- Full texts of the Ng and Jordan (2001) and Wang and Manning (2012) papers were not read. Their theorems, datasets and experiments are not verified here.
- The "harmless label noise" paper was read from its abstract only. Its claim about logistic regression is taken from that abstract.
- The Frénay and Verleysen survey and the Natarajan et al. paper were seen only from search results.
- No search was run for sentiment-specific label-noise studies beyond the first query.

## How to retrace this
1. Run the five queries above in `WebSearch` with mode `standard`. Results drift over time, so the exact URLs may change.
2. Fetch the URLs listed under "Pages fetched" in the order given. Expect the PDF URLs to fail, and use the HTML or abstract URLs.
3. Check that each source in `research_out.json` matches the page it names, and that the summary matches what that page says.
4. Compare the overlap statements in `answer` against the sources. The novelty claim is limited to what these searches found and makes no claim about the full literature.

## Output files
- `literature_review/research_out.json`: structured research output with numbered citations.
- `literature_review/reproducibility.md`: this file.
