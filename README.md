# uq_methods

[![tests](https://github.com/MehmetETiryaki/JSALT_UQ_Methods/actions/workflows/ci.yml/badge.svg)](https://github.com/MehmetETiryaki/JSALT_UQ_Methods/actions/workflows/ci.yml)

21 UQ methods for estimating how uncertain a language model or an agent is. These happen to be very scattered, so I combined these in an effort to be able to easily benchmark them.

Most of these are wrappers of other people's code, the table below links to the papers.

## Install

```
pip install "uq_methods @ git+https://github.com/MehmetETiryaki/JSALT_UQ_Methods"
```

This only needs numpy, and is enough for `auq_functionals`, `ptrue_uncertainty` and `dlexsim` with `metric="jaccard"`. For the rest:

```
pip install "uq_methods[all] @ git+https://github.com/MehmetETiryaki/JSALT_UQ_Methods"
python -m uq_methods.fetch
```

The second command downloads the original repos (about 2 MB, needs git). You can also give it names, for example `python -m uq_methods.fetch SAR logtoku`.

Use `[light]` instead of `[all]` if you do not want torch, see the Install column.

## Example

Works with only numpy:

```python
from uq_methods import auq_functionals, dlexsim, ptrue_uncertainty

# 3 answers to the same question, checking how different the words are
answers = ["Paris is the capital", "Paris is the capital", "Lyon is the capital"]
print("dlexsim", dlexsim(answers, metric="jaccard"))

# Asked the model if its answer is correct, P(yes) = 0.8
print("ptrue  ", ptrue_uncertainty(0.8))

# Confidences the agent gave at each step
print("auq    ", auq_functionals([0.9, 0.5, 0.7]))
```

Methods that need sampled answers with logprobs take a list of `Generation`:

```python
from uq_methods import Generation, semantic_entropy

gens = [Generation("Paris", seq_logprob_sum=-0.2, n_tokens=2),
        Generation("Lyon", seq_logprob_sum=-3.1, n_tokens=2)]
semantic_entropy(gens)
```

## Output

Higher score means more uncertain. Methods return `None` if they cannot give a score, for example `spectral_uq` with only one answer. Scores of different methods are not on the same scale, and some can be negative.

Exceptions:

- `psuff_ab_from_text` returns confidence, so use 1 - value
- `auq_functionals` returns a dict with 3 scores
- `matu_task_uncertainty` returns a dict with a score for each task

## Methods

The methods take the outputs from your system. Some of them load their own model from Hugging Face, this is the Loads column. A GPU is not required but would be helpful for methods that use encoder based models.

| Method | Family | Inputs | Install | Loads | Code | Paper |
|---|---|---|---|---|---|---|
| `semantic_entropy` | sampling-set | sampled answers (logprobs for `kind="grey"`) | all | deberta-v2-xlarge-mnli | wrapper of [semantic_uncertainty][se] | [Kuhn et al. 2023][p-kuhn], [Farquhar et al. 2024][p-farquhar] |
| `predictive_entropy` | sampling-set | logprobs of sampled answers | all | none | wrapper of [semantic_uncertainty][se] | [Malinin and Gales 2021][p-pe] |
| `dlexsim` | sampling-set | sampled answers | numpy (jaccard), light (meteor, rougel) | none | my code | [Fomicheva et al. 2020][p-dlex] |
| `spectral_uq` | sampling-set | sampled answers | all | deberta-large-mnli | wrapper of [UQ-NLG][uqnlg] | [Lin et al. 2024][p-lin] |
| `kernel_language_entropy` | sampling-set | sampled answers | all | deberta-large-mnli | wrapper of [kernel-language-entropy][kle] | [Nikitin et al. 2024][p-kle] |
| `semantic_density` | sampling-set | sampled answers with logprobs, the answer to score | all | deberta-large-mnli | my code, follows [semantic-density-paper][sd] | [Qiu and Miikkulainen 2024][p-sd] |
| `self_consistency` | sampling-set | the answer to score, sampled answers | light | none | wrapper of [multi-turn-conf][mtc] | [Wang et al. 2022][p-sc], [Zhang et al. 2026][p-mtc] |
| `sar` | sampling-set | sampled answers with logprobs (per token for `sar`, `tokensar`) | all | stsb-roberta-large | wrapper of [SAR][sar] | [Duan et al. 2024][p-sar] |
| `avg_token_nll` | single-sequence | token logprobs | light | none | wrapper of [agentuq][agentuq] | [Oh et al. 2026][p-agentuq] |
| `trajectory_nll` | single-sequence | token logprobs | light | none | wrapper of [agentuq][agentuq] | [Oh et al. 2026][p-agentuq] |
| `perplexity` | single-sequence | token logprobs | light | none | wrapper of [agentuq][agentuq] | [Oh et al. 2026][p-agentuq] |
| `min_chosen_prob` | single-sequence | token logprobs | light | none | wrapper of [agentuq][agentuq] | [Oh et al. 2026][p-agentuq] |
| `mean_topk_entropy` | single-sequence | token logprobs, top-k entropy per token | light | none | wrapper of [agentuq][agentuq] | [Oh et al. 2026][p-agentuq] |
| `logtoku` | per-token-logits | top-k raw logits per token, largest first | light | none | wrapper of [logtoku][logtoku] | [Ma et al. 2025][p-logtoku] |
| `ptrue_uncertainty` | model-probe | P(yes) when the model is asked if its answer is correct | numpy | none | my code, prompt format from [semantic_uncertainty][se] | [Kadavath et al. 2022][p-ptrue] |
| `parse_verbalized_confidence` | model-probe | model output with a confidence between 0 and 100 | light | none | wrapper of [multi-turn-conf][mtc] | [Zhang et al. 2026][p-mtc] |
| `psuff_ab_from_text` | model-probe | model output (A or B) with top logprobs | light | none | wrapper of [multi-turn-conf][mtc] | [Zhang et al. 2026][p-mtc] |
| `tracer` | trajectory | per-step scores `ui`, `da`, `do_agent`, `do_user` | all | bge-base-en-v1.5 | wrapper of [agent-tracer][tracer] | [Tayebati et al. 2026][p-tracer] |
| `saup` | trajectory | same as `tracer` | all | bge-base-en-v1.5 | wrapper of [agent-tracer][tracer] (not the original SAUP code) | [Zhao et al. 2024][p-saup] |
| `matu_task_uncertainty` | trajectory | two or more runs of each task | all | Qwen3-Embedding-0.6B | wrapper of [MATU][matu] | [Chen et al. 2026][matu] |
| `auq_functionals` | trajectory | confidence at each step | numpy | none | my code | [Zhang et al. 2026][p-auq] |

`dlexsim` uses METEOR by default, for that you also need to run `python -m nltk.downloader wordnet`. METEOR gives 0.5 similarity to two identical one word answers, so use `jaccard` or `rougel` if your answers are very short.

## Credit

Please cite the original paper if you use a method. I am not the author for any of these and take no credit for the methods themselves. The original repos are not copied here, `fetch` downloads them at these commits:

| Repo | Pinned commit | License |
|---|---|---|
| [semantic_uncertainty][se] | a8d9aa8 | BSD 3-Clause Clear |
| [agentuq][agentuq] | 364d9a0 | MIT |
| [UQ-NLG][uqnlg] | ecaea91 | MIT |
| [kernel-language-entropy][kle] | 1729093 | BSD 3-Clause Clear |
| [SAR][sar] | d45e01b | MIT |
| [multi-turn-conf][mtc] | d0f1a95 | no license file |
| [logtoku][logtoku] | 7790eeb | no license file |
| [MATU][matu] | 3b7c137 | MIT |
| [agent-tracer][tracer] | dba3de2 | MIT |
| [semantic-density-paper][sd] (not downloaded) | | Academic Public License, non-commercial |

## Tests

```
pip install ".[all,dev]"
python -m uq_methods.fetch
pytest
```

[se]: https://github.com/jlko/semantic_uncertainty
[agentuq]: https://github.com/deeplearning-wisc/agentuq
[uqnlg]: https://github.com/zlin7/UQ-NLG
[kle]: https://github.com/AlexanderVNikitin/kernel-language-entropy
[sar]: https://github.com/jinhaoduan/SAR
[mtc]: https://github.com/caiqizh/multi-turn-conf
[logtoku]: https://github.com/MaHuanAAA/logtoku
[matu]: https://github.com/tiejin98/MATU
[tracer]: https://github.com/sinatayebati/agent-tracer
[sd]: https://github.com/cognizant-ai-labs/semantic-density-paper
[p-kuhn]: https://arxiv.org/abs/2302.09664
[p-farquhar]: https://doi.org/10.1038/s41586-024-07421-0
[p-pe]: https://arxiv.org/abs/2002.07650
[p-dlex]: https://arxiv.org/abs/2005.10608
[p-lin]: https://arxiv.org/abs/2305.19187
[p-kle]: https://arxiv.org/abs/2405.20003
[p-sd]: https://arxiv.org/abs/2405.13845
[p-sc]: https://arxiv.org/abs/2203.11171
[p-mtc]: https://arxiv.org/abs/2601.02179
[p-sar]: https://arxiv.org/abs/2307.01379
[p-agentuq]: https://arxiv.org/abs/2602.05073
[p-logtoku]: https://arxiv.org/abs/2502.00290
[p-ptrue]: https://arxiv.org/abs/2207.05221
[p-tracer]: https://arxiv.org/abs/2602.11409
[p-saup]: https://arxiv.org/abs/2412.01033
[p-auq]: https://arxiv.org/abs/2601.15703
