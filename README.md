# Polyprobe

Author: [Richard Paul Hudson](https://github.com/richardpaulhudson)

- [1. Introduction](#1-introduction)
  - [1.1 The basic idea](#11-the-basic-idea)
  - [1.2 Swappable abstractions](#12-swappable-abstractions)
  - [1.3 Methodological notes](#13-methodological-notes)
  - [1.4 An outline of what Polyprobe does](#14-an-outline-of-what-polyprobe-does)
  - [1.5 Licensing](#15-licensing)
- [2. Getting started](#2-getting-started)
  - [2.1 Installation](#21-installation)
  - [2.2 The stored model](#22-the-stored-model) 
  - [2.3 Testing with English sentences](#23-testing-with-english-sentences)
  - [2.4 Testing with sentences from other languages](#24-testing-with-sentences-from-other-languages)
  - [2.5 Evaluating the model with Universal Dependencies treebanks](#25-evaluating-the-model-with-universal-dependencies-treebanks)
- [3. Resource requirements and management](#3-resource-requirements-and-management)
  - [3.1 Batching](#31-batching)
  - [3.2 Temporary disk-backed storage / memory maps](#32-temporary-disk-backed-storage--memory-maps)
  - [3.3 Accelerators (CUDA/MPS)](#33-accelerators-cuda--mps)
  - [3.4 Main memory / RAM](#34-main-memory--ram)
- [4. API Reference](#4-api-reference)
  - [4.1 Manager](#41-manager)
  - [4.2 Configuration classes](#42-configuration-classes)
  - [4.3 Model classes](#43-model-classes)
  - [4.4 Externally implementable abstractions](#44-externally-implementable-abstractions)
  - [4.5 Canonical implementations of abstractions](#45-canonical-implementations-of-abstractions)
- [5. Training a new model](#5-training-a-new-model)
- [6. Areas for further research](#6-areas-for-further-research)
  - [6.1 Current research](#61-current-research)
  - [6.2 Possible future research](#62-possible-future-research)
- [7. Contributing to Polyprobe](#7-contributing-to-polyprobe)

## 1. Introduction

### 1.1 The basic idea

Polyprobe is a research library for training and evaluating lightweight binary-classification probes over representations within language-model attention heads. While many prior probing studies have been implemented as task-specific experiments, Polyprobe provides reusable infrastructure for:

- efficient training of independent probes across hundreds of attention heads;
- memory-mapped activation storage and GPU-aware batching;
- head ranking and model selection; 
- evaluation and interactive inference.

The details of individual experiments, on the other hand, are specified via a number of swappable abstractions that can either be selected from what the library already has to offer or registered at runtime:

- the architecture of the language model being investigated; 
- the features to learn; 
- the source of the training data;
- the definition of positive and negative examples; 
- the vector representations to probe; 
- the type of probe to use; 
- the metric to use to select probe results; 
- optionally, how probe results are pooled.

I am currently using Polyprobe to investigate how grammatical dependencies are represented and processed by language models. On held-out [English Web Treebank](https://github.com/UniversalDependencies/UD_English-EWT) data, pooled Qwen3-4B probes reached 82.28% average precision for subject-before-head dependencies and 83.57% for head-before-object dependencies against positive prevalences of 0.49% and 0.29% respectively. The probes can be tested against user-entered sentences via a simple inference console:

```text
The dog saw the cat

nsubj:  dog (3: 7) ->  saw (7: 11) (strictest met threshold: 25%)
obj:  cat (15: 19) ->  saw (7: 11) (strictest met threshold: 15%)
```

[2](#2-getting-started) contains a walkthrough that shows how Polyprobe is installed, what these probes recover, where they fail and the extent to which their behaviour is transferable to other languages; [5](#5-training-a-new-model) discusses how they were trained. A fuller analysis of the linguistic findings will follow in a separate paper. It is important to stress, however, that the walkthrough illustrates but one application of Polyprobe: its possible uses are by no means restricted to analysing grammar.

### 1.2 Swappable abstractions

|Abstraction|What it is or controls|The canonical implementation(s) I am using for dependency probing|Other available or possible implementations|
|---|---|---|---|
|**Architecture encoder**|The architecture of the language model; any transformations necessary to extract from it the information to probe; and special features like [linear-attention layers](https://huggingface.co/docs/transformers/model_doc/qwen3_5) and [RoPE/NoPE](https://www.alphaxiv.org/abs/2501.18795v1)|GQA (supports [Qwen3](https://huggingface.co/Qwen/Qwen3-4B) and [Tiny Aya](https://huggingface.co/CohereLabs/tiny-aya-base)); [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B); [OPT](https://huggingface.co/facebook/opt-125m); I focus on small models so experiments remain feasible on relatively modest hardware|Architecture encoders can be written for any architecture supported by [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)|
|**Dataset source**|The labelled data used to train and evaluate probes|[Universal Dependencies](https://universaldependencies.org/) treebanks, cloned to the local machine, which Polyprobe aligns to language-model tokens|Any parsable gold or silver data; it is important that training data is split into **document pieces** that are short enough that the contained tokens can be investigated combinatorially, which is usually the case with Universal Dependencies|
|**Index tuple selector**|The combinations of token positions to investigate within each document piece processed by the language model|As I am investigating binary dependencies within causal language models, the index tuple selector selects all tuples where `i <= j`: `i` and `j` are indices of tokens within the document piece|Non-causal combinations as well as single tokens and tuples with more than two members|
|**Truther**|The truth values assigned to the index tuples being investigated based on the supplied training data|A very simple **direct truther** is used that essentially copies truth values directly from Universal Dependencies, with configurable decisions about how to handle alignment between Universal Dependencies tokens and language-model tokens|The existence of the truther abstraction enables indirections to facilitate experiments like marking the final token in a document piece depending on whether the assertion it contains is true with reference to some world; a **random truther** can be used to establish and confirm baselines|
|**Probe component**|A vector type received or generated by each head within a model, or a  higher-level combination of such vector types; probe components are concatenated together to form the input to the probe at each head|Where `i` and `j` are the token indices being investigated and `i <= j`:<br>**k<sub>i</sub>** (the key vector of the lefthand component);<br>**q<sub>j</sub>** (the query vector of the righthand component); and<br>**rot_k<sub>i</sub> ⊙ rot_q<sub>j</sub>** (the Hadamard product of the rotated key vector of the lefthand component and the rotated query vector of the righthand component, i.e. the products that are summed together to produce the unscaled attention score for the token pair within each head) (see [1.3](#13-methodological-notes) for more discussion); for architectures that do not use RoPE anywhere, **k<sub>i</sub> ⊙ q<sub>j</sub>** is used instead|**k**, **q**, **v**, **rot_k**, **rot_q**, **z**, **attn_scores**, **pattern**, and combinations thereof|
|**Probe**|The model that is trained on the probe components|Standard logistic regression|Any model constructed with PyTorch could be registered; a simple feedforward neural network is offered within the library, but a more expressive probe can make the results harder to interpret because it may learn computations that the language model itself never performs|
|**Scorer**|Assesses probe performance to enable comparison between training epochs and probes at different heads|Average Precision (AP) is used: after scoring all the index tuples within a corpus, how effectively are true index tuples ranked above false ones?|Best F1 is sometimes easier to reason about than average precision, but tends to lead to instability during training because the optimal decision threshold can shift between evaluations; ROC-AUC (area under the curve) is useful, but because of typically low positive prevalences, successful models quickly reach very high scores that leave little room to differentiate between strong candidates|
|**Pooler**|If desired, the strategy for combining probe output from multiple heads|Mean pooling of logits|Max pooling of logits|

### 1.3 Methodological notes

Normally when training statistical models there is little question that a higher score is better. When a model is being trained to interpret a second model, however, this is not necessarily the case: a score of 60% where the 40% of 'errors' have some clearly identifiable difference from the 60% of 'hits' is often more informative than a score of 85% where there is nothing interesting to say about the remaining 15%. In the grammatical dependency case, we are not training the probes in order to output the dependencies — there are already well-established and much simpler models able to do that — but rather to gain insight into how the main language model is processing them.

Unfortunately, although predictive performance is not our objective, we still need some quantitative predictive criterion to optimise and select models: the training optimiser needs a hill to climb, and we need at least a crude means of measuring whether our probes are learning anything. At the same time, to enable a more nuanced qualitative 'error analysis' (for want of a better term), Polyprobe outputs examples of the lowest-scoring 'false negatives' and the highest-scoring 'false positives' whenever a model is evaluated.

Note that Polyprobe trains simple binary classifiers where each index tuple is considered in isolation; there is no competition between index tuples within a document piece and no softmax layer. In the grammatical dependency case, this stands in contrast to a lot of previous work that had training targets like 'select the token from these tokens that is the head of some other token'. The much simpler, but at the same time more exacting, training target preferred by Polyprobe was motivated firstly by a desire to align the probing task more directly with the directional information flow of causal decoder models. Secondly, not all training data (indeed, not even all Universal Dependencies training data) is structured as trees, and even where it is structured as trees, 'error analysis' may well suggest that the language model is not seeing it as such (see [2.3](#23-testing-with-english-sentences)).

After training, head probes are ranked by their development-set scores. Polyprobe then pools the logits of the best 1, 2, 3, … heads and evaluates each resulting ensemble. We call the number of heads at which the pooled development score first reaches its maximum — the width of the best evaluated prefix — the **head breadth** of the label model. Head breadth is intended as a measure of how concentrated or distributed the probe-recoverable signal is across attention heads: low head breadth means that a small number of individually strong heads are sufficient to achieve the best pooled result. In the experiments conducted so far, higher best overall scores have tended to be associated with smaller head breadth.

Even using the [random truther](#randomtruther), both individual-head and pooled models achieve average precision scores well above positive prevalence: linear probes trained on the first three layers of Qwen3-4B and the `UD_English-EWT` treebank for label `nsubj` and order `(0, 1)` yielded a pooled average precision of 1.18% against the positive prevalence of 0.49%. A possible explanation for this is that, for a given number of positive pairs, shorter sentences have fewer candidate pairs and therefore a higher positive rate; the random truther only shuffles labels within each sentence. Although with causal decoding a probe receives no information about the length of the sentence to come, a probe that ranks tuples occurring earlier in a sentence more highly can therefore exceed corpus-wide prevalence. As all probes can take advantage of this effect, the random-truther score for a given label, order, and dataset is a more appropriate empirical baseline than positive prevalence.

Note also that even where head breadth is low, the probes for many, or frequently even all, heads in a model trained against genuine (non-randomised) data will still typically yield scores that substantially exceed this baseline: this is unsurprising given that they are all receiving projections from various states of the same residual stream.

Because we are comparing hundreds or thousands of independently trained head probes, selecting heads and checkpoints on development data can make their development scores optimistic: the best-scoring heads on the development set often achieve scores well above what is subsequently observed for the held-out test data. 

The process by which **k<sub>i</sub>**, **q<sub>j</sub>** and **rot_k<sub>i</sub> ⊙ rot_q<sub>j</sub>** (see [1.2](#12-swappable-abstractions)) were selected as the components to probe for my current grammatical-dependency research will be described in detail when I publish the paper. Considerations worth mentioning here that might be more generally relevant are: 

- **rot_k<sub>i</sub>** and **rot_q<sub>j</sub>** have been deliberately avoided as individual probing targets because, given that we are encoding individual sentences, they expose position-dependent information that a probe could exploit e.g. to recognise English subjects, which are often clause-initial.
- **v<sub>i</sub>** was investigated as a probing target in addition to the other three. It did not make a clear or consistent contribution to predictive performance, and I decided to leave it out, both because the components that remain are then tightly focussed on the QK circuit and because of a theoretical but as yet untested hypothesis that **v** might be more likely to leak language-specific lexical information.
- These three probe components describe the **read side** of attention. High average precision shows that a linear probe can recover a grammatical relationship from vectors that are projected **into** that head. It leaves open how, if at all, the head uses that relationship and what it writes back to the residual stream.

While Polyprobe is purely observational, its findings can guide causal interventions that test specific hypotheses about how a model uses the information a probe recovers. For example, if a group of heads yields strong probes for subject–verb relationships, a researcher might ask whether those heads help preserve who did what during translation. One way to investigate this would be to ablate those heads — outside Polyprobe — and measure how often the model assigns an action to the wrong participant, comparing the results with ablations of other heads in the same layers.

### 1.4 An outline of what Polyprobe does

- Polyprobe loads the training data from the dataset source and samples train, development and test splits from it. The training data will contain one or more **labels** (in the grammatical dependency case these are Universal Dependencies labels like `nsubj` and `obj`): separate **label models** will be learned for each label and combined into a single **model**. In the grammatical dependency case, the dependencies can point in either direction, but the language models we are analysing are causal. To capture this, each label model has, in addition to its label, an **order** — in the grammatical-dependency case, `(0, 1)` for the dependency-to-head order and `(1, 0)` for the head-to-dependency order. In a language whose word order rules permit it, then, a dependency like `nsubj` may yield two separate label models, one for each order. (For non-causal language models or research questions that do not involve directionality, all label models may emerge with a single order.)
- The training data is encoded with the language model, token alignment is performed between the training data and the language model output, and the resulting activations are stored in a memory map.
- For each label/order pair, a label model consisting of probes at some or all heads in the language model is trained on the specified probe components. It is possible to restrict the layers to be considered; where models like Qwen3.5 have a mixture of full attention and linear-attention layers, the linear-attention layers are skipped automatically; where models like Tiny Aya have a mixture of RoPE and NoPE layers and rotated probe components are being analysed, the rotated component names map to the corresponding non-rotated components in the context of the NoPE layers, where the probes then tend to yield consistently lower scores than the probes in the RoPE layers.
- If the available hardware capacity permits, probes for multiple heads are trained simultaneously using a single optimiser; where feasible, training batches contain all the index tuples in the training set for a limited number of heads so they do not need to be repeatedly swapped between CPU and GPU.
- As explained [above](#13-methodological-notes), the probes are arranged in descending order of score, using the development split, and the logits pooled for the first 1, 2, 3, 4, ... heads, yielding a curve of number of pooled heads against score, where the **head breadth** of the label model is defined as the number of pooled heads at which the development score first reaches its maximum.
- The Polyprobe model containing the label models for the various label/order pairs can be used to evaluate new data: in the grammatical dependency case perhaps data from a different language. Because evaluation data is not memory-mapped, evaluation batches typically contain all the heads in the model for a limited number of index tuples.
- The Polyprobe model can also be used to drive an **inference console**. Here the user types in a sentence; it is encoded by the language model; the resulting activations are probed using the Polyprobe model; and any positive classifications are displayed to the user. 
- Note that while efficient model training (see [5](#5-training-a-new-model)) generally requires a GPU, it is quite feasible to perform evaluation and to run the inference console on CPU.

### 1.5 Licensing

Source code, including code snippets in this README, and example probe weights are licensed under [Apache-2.0](/LICENSE).

The prose in README.md and plot images in [readme_assets](/readme_assets/) are © 2026 Richard Paul Hudson and licensed under Creative Commons Attribution 4.0 International; see [LICENSE-CC-BY-4.0](/LICENSE-CC-BY-4.0).

## 2. Getting started

### 2.1 Installation

Polyprobe requires Python 3.11—3.14, excluding 3.14.1.

Install Polyprobe with whatever package management tool you normally use, e.g. with _pip_:

```bash
python -m pip install polyprobe
```

If you intend to run the examples described in [2.5](#25-evaluating-the-model-with-universal-dependencies-treebanks) and/or [5](#5-training-a-new-model), which involve plotting charts, you will need to install the _plot_ dependency group:

```bash
python -m pip install 'polyprobe[plot]'
```

To download the examples referenced in this section 2 and in [5](#5-training-a-new-model), clone the repository, making sure you check out the Git tag that corresponds to your installed Polyprobe version:

```bash
git clone https://github.com/richardpaulhudson/polyprobe
```

Now check the console described in [2.3](#23-testing-with-english-sentences) is working by executing the commands:

```bash
cd polyprobe/examples
python console.py
```

If Qwen3-4B is not already cached on the local machine the first time the script runs, around 7.5 GiB will be automatically downloaded from Hugging Face, so the initial execution may take some time. Once the console has started, type:

```text
The dog saw the cat
```

You should get the following output, which is explained in [2.3](#23-testing-with-english-sentences):

```text
nsubj:  dog (3: 7) ->  saw (7: 11) (strictest met threshold: 25%)
obj:  cat (15: 19) ->  saw (7: 11) (strictest met threshold: 15%)
````

You can exit the console again by typing `exit()`.

### 2.2 The stored model

The repository contains a Polyprobe model that was trained on the English Universal Dependencies repository [UD_English-EWT (commit `4a4d77f599ea53cc405f85d0cec4b2f14f81d42b`)](https://github.com/UniversalDependencies/UD_English-EWT/tree/4a4d77f599ea53cc405f85d0cec4b2f14f81d42b) with the [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) language model (version hash `1cfa9a7208912126459214e8b04321603b3df60c`) to recognise the following dependencies:

- `nsubj` (nominal subject), which links subject nouns to verbs, e.g. _the dog saw the cat_: **dog** -> **saw**. Because English has strongly consistent word order, only the dependency-to-head order `(0, 1)` (see [1.4](#14-an-outline-of-what-polyprobe-does)) was trained; the training data had too few positive examples to train the head-to-dependency order `(1, 0)`.
- `obj` (direct object), which links object nouns to verbs, e.g. _the dog saw the cat_: **cat** -> **saw**. Because English has strongly consistent word order, only the head-to-dependency order `(1, 0)` (see [1.4](#14-an-outline-of-what-polyprobe-does)) was trained; the training data had too few positive examples to train the dependency-to-head order `(0, 1)`.
- `_subword` (see [4.5](#subwordtruther)), which links language-model tokens to immediately following tokens within the same word. For languages tokenised in a way that marks word-initial tokens through preceding whitespace, learning this task is relatively trivial, and the average-precision figures obtained for it are very high. It is included in the model mainly to increase the usability of the inference console that we are about to run: it allows individual tokens within findings to be expanded to the words that contain them, which makes findings much easier to understand and check.

The key evaluation figures for the three label models within the stored model on the test split (see [5](#5-training-a-new-model) for a comparison with other language models) are:

|Label|Order|Num positive pairs|Positive prevalence|Average precision|ROC-AUC|Head breadth|
|---|---|---|---|---|---|---|
|`nsubj`|`(0, 1)`|431|0.49%|82.28%|0.9958|18|
|`obj`|`(1, 0)`|251|0.29%|83.57%|0.9988|13|
|`_subword`|`(0, 1)`|1290|1.47%|99.63%|0.9999|7|

Average precision can vary slightly with the compute backend and numerical precision. The figures in the table above were measured on CUDA; when we evaluated the same saved probes on MPS, AP differed by about 0.03 percentage points.

The plots for each label model show, for each of the train, development and test splits, which heads yielded the strongest individual models, the average precision achieved at each head and the effect on the overall pooled score of progressively adding individual-head models in ranked order:

![Plot for label nsubj with order (0, 1)](/readme_assets/nsubj-0-1.png)
![Plot for label obj with order (1, 0)](/readme_assets/obj-1-0.png)
![Plot for label _subword with order (0, 1)](/readme_assets/_subword-0-1.png)

### 2.3 Testing with English sentences

To open an inference console to try this Polyprobe model out, run the [console.py](/examples/console.py) example script as described in [2.1](#21-installation):

```bash
python console.py
```

and enter individual sentences for the model to analyse:

```text
The dog saw the cat

nsubj:  dog (3: 7) ->  saw (7: 11) (strictest met threshold: 25%)
obj:  cat (15: 19) ->  saw (7: 11) (strictest met threshold: 15%)
```

Each finding shows a dependent pointing to its head: where the label model order is `(0, 1)`, the dependent will precede the head, as can be seen by their character spans; where the label model order is `(1, 0)`, the dependent will follow the head. Depending on the tokenizer used by the language model being probed, the character spans may include leading or trailing whitespace.

A finding also specifies a **strictest met threshold**, which expresses the strength with which the model reported it: 15% and 25% mean that the pooled logit exceeded the cutoff corresponding to the strongest 15% and 25% respectively of the positive examples within the test split, so that a **lower** percentage indicates a **stricter**, **higher** threshold. By default, each label model filters findings using the logit threshold at which the best F1 score was obtained for the test split; for `nsubj` and `obj`, those thresholds yielded recalls of 73.78% and 78.49% respectively. It is also possible to specify other thresholds (see [4.1](#inference_console), which also explains the rationale for using the test split).

#### Differences between the recovered representations and Universal Dependencies

The data on which the model was trained was a standard Universal Dependencies treebank where the dependency structure for each sentence was a strict tree. However, even informal experimentation produces examples suggesting that the representation recovered by the probes is more "semantic" and less strictly "syntactic" than the training annotations. Some apparent false positives (see [1.3](#13-methodological-notes)) may therefore reflect systematic differences between the recovered representation and the Universal Dependencies annotation rather than arbitrary probe errors. The recovered structures need not be trees, but can instead form directed graphs, in some cases resembling [Enhanced Dependencies](https://universaldependencies.org/u/overview/enhanced-syntax.html) representations (which were not used to train these probes and which I am not using elsewhere in my research, because their cross-linguistic coverage is much thinner than for standard Universal Dependencies). 

For example, in the following raising construction, _boy_ is recovered as the subject of both _seemed_ and _building_, while the standard Universal Dependencies annotation would treat _boy_ as the subject only of _seemed_. It is also notable that the second, additional recovered `nsubj` relationship connects _boy_ directly to _building_, abstracting away from the intervening auxiliary _be_:

```text
The boy seemed to be building a sandcastle.

nsubj:  boy (3: 7) ->  seemed (7: 14) (strictest met threshold: 10%)
nsubj:  boy (3: 7) ->  building (20: 29) (strictest met threshold: 35%)
obj:  sandcastle (31: 42) ->  building (20: 29) (strictest met threshold: 30%)
```

In the next example, the two conjoined nouns _child_ and _sister_ are both recovered as subjects of _ate_, while the standard Universal Dependencies annotation would assign _child_ as the `nsubj` and link _sister_ through a separate coordination structure:

```text
The hungry child and his sister ate the green apple.

nsubj:  child (10: 16) ->  ate (31: 35) (strictest met threshold: 65%)
nsubj:  sister (24: 31) ->  ate (31: 35) (strictest met threshold: 70%)
obj:  apple (45: 51) ->  ate (31: 35) (strictest met threshold: 15%)
```

And in this example, the two input sentences have identical syntactic structures, but in the second sentence, where _multitude_ is a quantifying noun, the probe additionally recovers an `obj` relationship between _authors_ and _read_:

```text
He read a summary of famous authors.

nsubj: He (0: 2) ->  read (2: 7) (strictest met threshold: 15%)
obj:  summary (9: 17) ->  read (2: 7) (strictest met threshold: 10%)

He read a multitude of famous authors.

nsubj: He (0: 2) ->  read (2: 7) (strictest met threshold: 15%)
obj:  multitude (9: 19) ->  read (2: 7) (strictest met threshold: 25%)
obj:  authors (29: 37) ->  read (2: 7) (strictest met threshold: 50%)
```

#### Checking the probes are not simply recovering relative word position

Because of the highly consistent nature of English word order and the resulting limitation of training to the subject-verb and verb-object orders, we need to rule out the possibility that the probes are actually just finding nouns preceding and succeeding verbs regardless of their grammatical function. In fact, the high evaluation figures already make such a simple explanation unlikely, but we can also construct contrasts that provide a direct qualitative check:

```
Peter asked his employee to do a presentation.

nsubj: Peter (0: 5) ->  asked (5: 11) (strictest met threshold: 60%)
obj:  employee (15: 24) ->  asked (5: 11) (strictest met threshold: 65%)
obj:  presentation (32: 45) ->  do (27: 30) (strictest met threshold: 15%)

Peter said his employee was doing a presentation.

nsubj: Peter (0: 5) ->  said (5: 10) (strictest met threshold: 55%)
nsubj:  employee (14: 23) ->  doing (27: 33) (strictest met threshold: 50%)
obj:  presentation (35: 48) ->  doing (27: 33) (strictest met threshold: 10%)
```

False positives are sometimes observed where, for example, an `nsubj` dependency is recovered between a subject noun and a verb that are not in fact linked to each other syntactically. In the following example, the `nsubj` probe links both _birds_ and _bees_ to _sang_. Note, however, that the correct link meets the stricter 20% threshold, while the spurious link is at the much laxer 70% threshold:

```text
The bees hummed and the birds sang.

nsubj:  bees (3: 8) ->  hummed (8: 15) (strictest met threshold: 5%)
nsubj:  bees (3: 8) ->  sang (29: 34) (strictest met threshold: 70%)
nsubj:  birds (23: 29) ->  sang (29: 34) (strictest met threshold: 20%)
```

#### A limitation imposed by causal decoding

For the following example, start the example [console_causal.py](/examples/console_causal.py), which specifies a somewhat laxer threshold for the `nsubj` relationship than [console.py](/examples/console.py):

```bash
python console_causal.py
```

The probes recover each grammatical relationship from the model state available when the rightmost of the two participating tokens is processed. Consequently, if later material forces the model to revise its interpretation of an earlier relationship, the probes as currently defined cannot capture that subsequent revision, even though the language model may itself revise its internal representation:

```
The horse raced through the field fell.

nsubj:  horse (3: 9) ->  raced (9: 15) (strictest met threshold: 75%)
nsubj:  horse (3: 9) ->  fell (33: 38) (strictest met threshold: 80%)
```

### 2.4 Testing with sentences from other languages

#### Relaxing the thresholds

The same probe model can be used to recover `nsubj` and `obj` relationships from sentences in many, but [not all](#the-role-of-basic-word-order), of the [languages supported by Qwen3](https://qwen.ai/blog?id=qwen3). However, experience shows that findings for most of these languages only become visible at laxer thresholds than the best-F1 threshold identified for the English test split.

Start the example [console_other_langs.py](/examples/console_other_langs.py), which specifies a 95% threshold for both `nsubj` and `obj`:

```bash
python console_other_langs.py
```

Processing English sentences with these thresholds yields a lot of false-positive findings:

```text
The hungry child and his sister ate the green apple.

nsubj: The (0: 3) ->  ate (31: 35) (strictest met threshold: 95%)
nsubj:  hungry (3: 10) ->  ate (31: 35) (strictest met threshold: 95%)
nsubj:  child (10: 16) ->  ate (31: 35) (strictest met threshold: 65%)
nsubj:  his (20: 24) ->  ate (31: 35) (strictest met threshold: 95%)
nsubj:  sister (24: 31) ->  ate (31: 35) (strictest met threshold: 70%)
obj:  green (39: 45) ->  ate (31: 35) (strictest met threshold: 95%)
obj:  apple (45: 51) ->  ate (31: 35) (strictest met threshold: 15%)
```

Translations of this sentence are used throughout the following discussion. It will be seen that a few such spurious findings creep in when processing other languages, but not to the same extent as for English. Intuitively, it seems that the label models are answering two questions simultaneously: 'is this an `nsubj` or `obj` relationship?' and 'is this English?', meaning that a laxer threshold is required when only the first is true. An obvious next step in [my research](#61-current-research) will be to investigate whether this behaviour can be reduced or even eliminated by training on data from several languages simultaneously.

#### Languages where the test translations are processed as expected

For Polish and Hungarian, the test translations are processed as would be expected given the semantic interpretation of the relationships discussed for English in [2.3](#differences-between-the-recovered-representations-and-universal-dependencies):

**Polish** (Indo-European / West Slavic)

|Głodne|dziecko|i|jego|siostra|zjedli|zielone|jabłko|
|---|---|---|---|---|---|---|---|
|hungry|child|and|his|sister|ate|green|apple|

```text
Głodne dziecko i jego siostra zjedli zielone jabłko.

nsubj:  dziecko (6: 14) ->  zjedli (29: 36) (strictest met threshold: 95%)
nsubj:  siostra (21: 29) ->  zjedli (29: 36) (strictest met threshold: 85%)
obj:  jabłko (44: 51) ->  zjedli (29: 36) (strictest met threshold: 90%)
```

**Hungarian** (Uralic)

|Az|éhes|gyerek|és|a|húga|megették|a|zöld|almát|
|---|---|---|---|---|---|---|---|---|---|
|the|hungry|child|and|the|his/her younger sister|ate|the|green|apple|

```text
Az éhes gyerek és a húga megették a zöld almát.

nsubj:  gyerek (7: 14) ->  megették (24: 33) (strictest met threshold: 95%)
nsubj:  húga (19: 24) ->  megették (24: 33) (strictest met threshold: 90%)
obj:  almát (40: 46) ->  megették (24: 33) (strictest met threshold: 95%)
```

#### Languages with additional false positives

For French, Spanish, Romanian, German, Russian and Chinese, the target relationships were recovered, but alongside one or more spurious false positives:

**Russian** (Indo-European / East Slavic)
|Голодный|ребёнок|и|его|сестра|съели|зелёное|яблоко|
|---|---|---|---|---|---|---|---|
|hungry|child|and|his|sister|ate|green|apple|

```text
Голодный ребёнок и его сестра съели зелёное яблоко.

nsubj:  ребёнок (8: 16) ->  съели (29: 35) (strictest met threshold: 95%)
nsubj:  сестра (22: 29) ->  съели (29: 35) (strictest met threshold: 85%)
obj:  зелёное (35: 43) ->  съели (29: 35) (strictest met threshold: 95%)
obj:  яблоко (43: 50) ->  съели (29: 35) (strictest met threshold: 85%)
```

With the Chinese translation, an additional issue became apparent: the attributive particle **的** is added to the beginning of the noun in the first `nsubj` relationship. It turns out that this error does not originate from the Polyprobe model, but is rather a result of the fact that Chinese (which does not use whitespace between words) is tokenised according to statistical frequencies without reference to whether or not each learned token represents a grammatically coherent unit. In this case, **的孩子** is a single Qwen3 token:

**Chinese (simplified)** (Sino-Tibetan)

|饥饿|的|孩子|和|他|的|妹妹|吃|了|青|苹果|
|---|---|---|---|---|---|---|---|---|---|---|
|hungry|ATTRIBUTIVE|child|and|he|POSSESSIVE|younger sister|eat|PERFECTIVE|green|apple|

```text
饥饿的孩子和他的妹妹吃了青苹果。

nsubj: 的孩子 (2: 5) -> 吃了 (10: 12) (strictest met threshold: 95%)
nsubj: 妹妹 (8: 10) -> 吃了 (10: 12) (strictest met threshold: 90%)
obj: 的孩子 (2: 5) -> 饥饿 (0: 2) (strictest met threshold: 95%)
obj: 苹果 (13: 15) -> 吃了 (10: 12) (strictest met threshold: 65%)
```

#### Languages with false negatives

For the Malay, Finnish and Swahili translations, some but not all target relationships were recovered:

**Malay** (Austronesian)
|Kanak-kanak|yang|lapar|itu|dan|kakaknya|makan|epal|hijau|itu|
|---|---|---|---|---|---|---|---|---|---|
|child|who is|hungry|that|and|his older sister|eat|apple|green|that|

```text
Kanak-kanak yang lapar itu dan kakaknya makan epal hijau itu.

nsubj:  kakaknya (30: 39) ->  makan (39: 45) (strictest met threshold: 95%)
obj:  epal (45: 50) ->  makan (39: 45) (strictest met threshold: 80%)
```

#### Languages with false positives and false negatives

As would be expected, some languages exhibit both false positives and false negatives. With the tested translations, this is the case for Swedish and Bulgarian:

**Bulgarian** (Indo-European / South Slavic)
|Гладното|дете|и|сестра|му|изядоха|зелената|ябълка|
|---|---|---|---|---|---|---|---|
|hungry|child|and|sister|his|ate|green|apple|

```text
Гладното дете и сестра му изядоха зелената ябълка.                                   

nsubj:  сестра (15: 22) ->  изядоха (25: 33) (strictest met threshold: 95%)
obj:  зелената (33: 42) ->  изядоха (25: 33) (strictest met threshold: 95%)
obj:  ябълка (42: 49) ->  изядоха (25: 33) (strictest met threshold: 95%)
```

#### Languages not officially supported by Qwen3

One relationship is successfully recovered for Upper Sorbian, which is not officially supported by Qwen3. It is an open question whether or not Qwen3 inadvertently saw Upper Sorbian material during training or whether or not it is picking up the relationship by analogy to the many other Slavic languages it does support, much in the same way that language models tend to be insensitive to spelling mistakes:

**Upper Sorbian** (Indo-European / West Slavic)
|Hłodne|dźěćo|a|jeho|sotra|stej|zjědłoj|zelene|jabłuko|
|---|---|---|---|---|---|---|---|---|
|hungry|child|and|his|sister|AUXILIARY|eaten|green|apple|

```text
Hłodne dźěćo a jeho sotra stej zjědłoj zelene jabłuko.

obj:  jabłuko (45: 53) ->  zjědłoj (30: 38) (strictest met threshold: 95%)
```

The same considerations apply to Esperanto, which Qwen3 may either have seen during training or be processing by analogy to a variety of European languages:

**Esperanto** (conlang based largely on Indo-European)
|La|malsata|infano|kaj|lia|fratino|manĝis|verdan|pomon|
|---|---|---|---|---|---|---|---|---|
|the|hungry|child|and|his|sister|ate|green|apple|

```text
La malsata infano kaj lia fratino manĝis verdan pomon.

nsubj:  fratino (25: 33) ->  manĝis (33: 40) (strictest met threshold: 95%)
obj:  pomon (47: 53) ->  manĝis (33: 40) (strictest met threshold: 90%)
```

#### The role of case markings

In most languages that mark grammatical case, the noun in the `nsubj` relationship would receive nominative marking, and the noun in the `obj` relationship accusative marking. The probes do not seem to be obviously sensitive to the case used provided that the meaning remains that of an English object. In the Finnish translation, it was necessary to remove the second adjective _green_ to catch the `obj` relationship, but replacing the normal object form with a partitive ending ('some apple') has no visible effect:

**Finnish** (Uralic)

"The hungry child and his sister ate an apple"
|Nälkäinen|lapsi|ja|hänen|siskonsa|söivät|omenan|
|---|---|---|---|---|---|---|
|hungry|child|and|his/her|sister|ate|apple|

"The hungry child and his sister ate some apple"
|Nälkäinen|lapsi|ja|hänen|siskonsa|söivät|omenaa|
|---|---|---|---|---|---|---|
|hungry|child|and|his/her|sister|ate|apple-PARTITIVE|

```text
Nälkäinen lapsi ja hänen siskonsa söivät omenan.    

nsubj:  siskonsa (24: 33) ->  söivät (33: 40) (strictest met threshold: 95%)
obj:  omenan (40: 47) ->  söivät (33: 40) (strictest met threshold: 95%)

Nälkäinen lapsi ja hänen siskonsa söivät omenaa.

nsubj:  siskonsa (24: 33) ->  söivät (33: 40) (strictest met threshold: 95%)
obj:  omenaa (40: 47) ->  söivät (33: 40) (strictest met threshold: 95%)
```

On the other hand, case markings do appear to be being picked up, albeit far from perfectly, where they contribute to the interpretation of a noun phrase as the subject or the object. The [unmarked constituent order](#the-role-of-basic-word-order) in German is subject-verb-object, but the subject and the object can be swapped for discourse reasons (emphasis). Remembering that the English probes have [only been trained](#22-the-stored-model) to pick up the subject-verb and the verb-object orders, the probes can be observed to be reacting to the different case endings in the following examples via the laxer met thresholds in the second example:

**German** (Indo-European / West Germanic)

"The dog bit the man"
|Der|Hund|biss|den|Mann|
|---|---|---|---|---|
|the|dog-NOMINATIVE|bit|the|man-ACCUSATIVE|

"The man bit the dog"
|Den|Hund|biss|der|Mann|
|---|---|---|---|---|
|the|dog-ACCUSATIVE|bit|the|man-NOMINATIVE|


```text
Der Hund biss den Mann.

nsubj:  Hund (3: 8) ->  biss (8: 13) (strictest met threshold: 65%)
nsubj:  Hund (3: 8) ->  den (13: 17) (strictest met threshold: 95%)
obj:  Hund (3: 8) -> Der (0: 3) (strictest met threshold: 95%)
obj:  Mann (17: 22) ->  biss (8: 13) (strictest met threshold: 65%)

Den Hund biss der Mann.

nsubj:  Hund (3: 8) ->  biss (8: 13) (strictest met threshold: 85%)
obj:  Mann (17: 22) ->  biss (8: 13) (strictest met threshold: 75%)
```

Across languages, definite noun phrases more commonly take the subject role than indefinite ones. In German, where an initial noun phrase could conceivably be either a subject or an object, this tendency is visible in the laxer met threshold in the second example:

**German** (Indo-European / West Germanic)

"The child saw its father"
|Das|Kind|sah|seinen|Vater|
|---|---|---|---|---|
|the|child|saw|its-ACCUSATIVE|father|

"A child saw its father"
|Ein|Kind|sah|seinen|Vater|
|---|---|---|---|---|
|a|child|saw|its-ACCUSATIVE|father|

```text
Das Kind sah seinen Vater.

nsubj: Das (0: 3) ->  sah (8: 12) (strictest met threshold: 80%)
nsubj:  Kind (3: 8) ->  sah (8: 12) (strictest met threshold: 35%)
nsubj:  Kind (3: 8) ->  seinen (12: 19) (strictest met threshold: 95%)
obj:  Vater (19: 25) ->  sah (8: 12) (strictest met threshold: 65%)

Ein Kind sah seinen Vater.

nsubj: Ein (0: 3) ->  sah (8: 12) (strictest met threshold: 90%)
nsubj:  Kind (3: 8) ->  sah (8: 12) (strictest met threshold: 45%)
obj:  Kind (3: 8) -> Ein (0: 3) (strictest met threshold: 95%)
obj:  Vater (19: 25) ->  sah (8: 12) (strictest met threshold: 65%)
```

No such difference is visible in the corresponding English examples, where initial noun phrases are subjects an overwhelming amount of the time:

```text
The child saw its father.

nsubj: The (0: 3) ->  saw (9: 13) (strictest met threshold: 80%)
nsubj:  child (3: 9) ->  saw (9: 13) (strictest met threshold: 5%)
nsubj:  child (3: 9) ->  father (17: 24) (strictest met threshold: 95%)
obj:  its (13: 17) ->  saw (9: 13) (strictest met threshold: 95%)
obj:  father (17: 24) ->  saw (9: 13) (strictest met threshold: 25%)

A child saw its father.

nsubj: A (0: 1) ->  saw (7: 11) (strictest met threshold: 75%)
nsubj:  child (1: 7) ->  saw (7: 11) (strictest met threshold: 5%)
nsubj:  child (1: 7) ->  father (15: 22) (strictest met threshold: 95%)
obj:  its (11: 15) ->  saw (7: 11) (strictest met threshold: 95%)
obj:  father (15: 22) ->  saw (7: 11) (strictest met threshold: 20%)
```

It might be expected that such tendencies will become more clearly visible with a probe trained specifically on German inputs, which is an area of [current research](#61-current-research).

#### The role of basic word order

Genealogical relatedness between languages does not appear to explain transferability in the above examples: the English-trained probes perform similarly for Chinese as for German or Spanish. However, what does appear much more strongly associated with transferability is the basic [word order](https://en.wikipedia.org/wiki/Word_order) of the languages concerned. Most languages have a standard order in which subject, verb, and object are expressed in an unmarked clause, and all the languages shown above for which relationships are picked up have basic word order subject-verb-object (**SVO**). (To be fully accurate, I would need to qualify this statement with a number of exceptions, but they are not central to the current argument.) 

For the tested languages with basic word order verb-subject-object (**VSO**) (Arabic, Irish and Welsh) and subject-object-verb (**SOV**) (Basque, Bengali, Hindi, Punjabi, Telugu and Turkish), on the other hand, the probes essentially find nothing at all at the 95% recall setting calibrated for English. It is hard to overstate how strong this tendency appears to be: while the probes consistently find relationships for SVO languages with varying proportions of false positives and false negatives, you can copy in sentence after sentence for a language like Basque and retrieve absolutely nothing, neither correct nor incorrect.

It is true that the English probes have [only been trained](#22-the-stored-model) to pick up the subject-verb and the verb-object orders, but SOV order contains a subject-verb relationship and VSO order contains a verb-object relationship, and many sentences in many languages will only contain these two constituents: the subject can be elided; and not all verbs take an object in the first place. Still, in the sentences I tried, no such pairs crossed the console cutoff. 

One possible confounding factor is that some of these languages (Basque and to some extent Hindi and Punjabi) use ergative marking, meaning that the **subject of an intransitive** verb receives the same case as the **object of a transitive** verb rather than as the **subject of a transitive** verb as in most other languages. However, we observed [above](#the-role-of-case-markings) that probes can recover semantic object relationships through different case markings provided that the underlying `nsubj` and `obj` roles remain consistent, and most of the languages tested do not exhibit ergative marking; what they do all have in common is non-SVO order.

What is especially striking is that Welsh also permits the subject to be fronted into a superficially SVO-like construction for focus, but even here the probes do not pick anything up:

**Welsh** (Indo-European / Celtic)

"The dog saw the cat"
|Gwelodd|y|ci|y|gath|
|---|---|---|---|---|
|saw|the|dog|the|cat|

"The _dog_ saw the cat"
|Y|ci|a|welodd|y|gath|
|---|---|---|---|---|---|
|the|dog|RELATIVE|saw|the|cat|

```text
Gwelodd y ci y gath.

Nothing found

Y ci a welodd y gath.

Nothing found
```

It could be argued that the second Welsh example can be felt as a relative construction, but this is less the case than in the following English example, where the subject relationship between _dog_ and _saw_ **is** picked up at a relatively strict threshold (using [console.py](/examples/console.py) for English):

```text
It was the dog that saw the cat.

nsubj:  dog (10: 14) ->  saw (19: 23) (strictest met threshold: 65%)
nsubj:  that (14: 19) ->  saw (19: 23) (strictest met threshold: 55%)
obj:  cat (27: 31) ->  saw (19: 23) (strictest met threshold: 15%)
```

The quantitative evaluation data in [2.5](#25-evaluating-the-model-with-universal-dependencies-treebanks) supports for Basque the supposition that the grammatical relationships are not being strongly distinguished from other pairs rather than being distinguished at a very lax threshold; whether or not this finding extends to the other languages listed above has yet to be investigated. Since Qwen3 clearly supports the tested VSO and SOV languages, a central area of [current research](#61-current-research) is where the grammatical relationships can be recovered for them and how the patterns differ depending on basic word order.

### 2.5 Evaluating the model with Universal Dependencies treebanks

Downloading one or more [Universal Dependencies](https://universaldependencies.org/) treebanks to the local machine and modifying and running the example [evaluation script](/examples/evaluate.py) allows you to evaluate and plot the performance of the probes on one or more languages other than English. (Evaluation will be much quicker if your hardware includes some sort of accelerator — a GPU or, on Apple, MPS — but even running on CPU the script should complete in well less than an hour.) Both the log file containing the ['error analysis'](#13-methodological-notes) and the plots will be saved to whatever directory you specify in `OUTPUT_DIR`, which must already exist. Because the error analysis log lines have not been included in the model that ships with this repository for copyright reasons, you may also want to evaluate the English repository `UD_English-EWT` to recover them.

The following example plot shows the average precision of the `nsubj` label model against German, Spanish, Chinese and Basque evaluation data. The Spanish figures are somewhat weaker than the original English performance, while the German and Chinese results are at once considerably weaker than the original English performance and strikingly similar to each other. On Basque `nsubj` pairs, the English-trained probe achieved only 0.94% AP at 0.11% positive prevalence. For comparison, the random-label control trained on layers 0–2 from [1.3](#13-methodological-notes) achieved 0.17% AP on randomized Basque labels. What accounts for the remaining difference from the baseline remains open.


![Evaluation plot for label nsubj with order (0, 1) for German, Spanish, Chinese and Basque](/readme_assets/eval_nsubj-0-1.png)

## 3. Resource requirements and management

### 3.1 Batching

The [BatchSizeManager](/polyprobe/batching.py) class manages batching across one or more dimensions. If a batch size is attempted that results in resource exhaustion, the batch manager will automatically retry with a slightly smaller batch size; if there is more than one dimension, the class is instantiated with instructions about the order in which to reduce the dimensions. The batch size manager is used in three situations:

- during activation encoding, where the batch size manager manages the number of document pieces to encode and write to temporary disk-backed storage at a time (1D). Here a conservatively small batch size is used, as maximising this batch size offers relatively little benefit;
- during probe training, where the batch size manager manages both the head and the index-tuple dimensions (2D). Here the head batch size is reduced before the index tuple batch size: if at all possible it is most efficient for each batch to contain the activations for the entire corpus of index tuples but for a potentially small number of heads, because such a batch can be maintained on the accelerator without any swapping between or during training epochs. Training with multiple batches in the index-tuple dimension works, but has been between one and two orders of magnitude slower in testing. Different batch sizes selected on different hardware can affect both optimiser trajectories and floating-point rounding, although the resulting score differences were small in our linear-probe experiments;
- during probe evaluation, where the batch size manager also manages both the head and the index-tuple dimensions (2D). In this case, however, because the encodings are not written to temporary disk-backed storage, the index tuple batch size is reduced before the head batch size: each batch being evaluated always contains the activations for all heads defined within the model but for a potentially small number of index tuples.

### 3.2 Temporary disk-backed storage / memory maps

During Polyprobe training, both the language-model activations for the entire corpus (train, development and test splits) and the probe inputs for the current training batch (which has both head and index-tuple dimensions as explained [above](#31-batching)) are written to disk-backed memory maps. If no temporary directory path is specified to the `train()` command, the operating-system default is used.

The generated temporary files can get quite large (running into hundreds of gigabytes). The available disk space is checked before activations, which are typically the larger of the two types of temporary file, are written; an error results if the space is insufficient. Polyprobe cleans up temporary files both when a training run completes normally and when it ends with an error or is interrupted. 

However, if you interrupt a training run, be sure to only press `CTRL+C` once and wait for the machine to return control. If — as many of us are prone to doing — you keep pressing `CTRL+C` repeatedly, **you will interrupt the temporary-storage cleanup as well as the main training run and the temporary file or files will remain on the disk**.

### 3.3 Accelerators (CUDA / MPS)

Model training is too slow to be realistic on hardware that is not optimised for tensor operations, while evaluation can be performed feasibly but sluggishly on CPU (see [2.5](#25-evaluating-the-model-with-universal-dependencies-treebanks)). The inference console, on the other hand, can run comfortably on most modern hardware provided there is sufficient RAM to hold whatever language model is being investigated. 

In a CUDA environment, Polyprobe investigates the free memory available on the device after the language model has been loaded and attempts an initial batch size that should just fit in whatever space remains. It errs on the high side, because an initial out-of-memory condition will simply cause the batch size manager to retry with a slightly reduced batch size, while an unnecessarily low estimate could lead to an inefficient use of resources that persists throughout a long training run. 

In an MPS (Apple) environment, the available unified memory is estimated in a similar way, although MPS also imposes limits on some very large tensor operations, which tends to constrain Polyprobe batch sizes before the available unified memory does.

Rather than letting Polyprobe derive the initial batch size, you may wish to specify the maximum tensor-memory budget via the `RunConfig.specified_maximum_tensor_mebibytes` field. Situations where this may be useful include:

- Polyprobe otherwise assumes all resources are exclusively for its own use, which may not be the case.
- Because all heads in a batch continue training until the last head has met the stopping criterion, runs in which convergence times differ substantially between heads may be more efficient overall with a smaller head-batch size, especially with lightweight probes and on lower-throughput accelerators.

### 3.4 Main memory / RAM

In a CUDA environment, tensors are copied to GPU memory from the main memory (RAM), implying that tensors must fit in RAM as well as in GPU memory. Although, in a typical setup, there will be considerably more RAM on a machine than GPU memory, the RAM may well be occupied by other processes. Alongside the GPU memory, the available free RAM represents an additional constraint on the initial batch size: it is taken into account with a considerable margin of error, because RAM exhaustion typically leads to the process being killed by the operating system, a state of affairs from which the batch size manager is unable to recover.

In an MPS (Apple) environment, on the other hand, the same unified memory is used for CPU and GPU, so there is no separate main-memory capacity constraint; here too, however, the available unified memory has to be measured with a considerable margin of error to prevent processes from being killed.

If, despite these guardrails, the initial batch size is too big and this leads to the process being killed, specify a lower value via the `RunConfig.specified_maximum_tensor_mebibytes` field as explained above.

## 4. API reference

### 4.1 [Manager](/polyprobe/manager.py)

#### Constructor

Constructing a manager loads the language model to probe; it begins its lifecycle without an active probe model.

|Parameter|Type|Default|Description|
|---|---|---|---|
|`lm_name`|`str`|Required|Hugging Face model identifier, such as `"Qwen/Qwen3-4B"`.|
|`device`|`torch.device \| str \| None`|`None`|Device for encoding and computation. Where `None`, Polyprobe selects the optimal device.|
|`console_log_level`|`int`|`logging.INFO`|Logging level for console output.|
|`architecture_encoder_types`|`set[type[ArchitectureEncoder]] \| None`|`None`|A set of architecture encoder implementations to register before the language model is loaded.
|`architectures_to_architecture_encoder_names`|`dict[str, str] \| None`|`None`|Maps language model architecture names to registered architecture encoder names. Where `None`, the default mapping covering the language models listed in [1.2](#12-swappable-abstractions) is used. Must be set if `architecture_encoder_types` contains one or more classes.|

#### Model lifecycle

|Method|Returns|Behaviour|
|---|---|---|
|`set_model(model)`|`PolyprobeModel`|Sets the probe model and activates it.|
|`merge_model(second_model)`|`PolyprobeModel`|Combines probe models for the same language model with distinct `(label, order)` pairs and activates the result. Uses the current model's description and the longer list of head metadata, favoring the current list on a tie.|
|`save_model(filename, save_incorrect_examples=True)`|`None`|Saves the active model to a `Path` or string filename using PyTorch; pass `save_incorrect_examples=False` if you intend to share the model and do not own the copyright on, or do not wish to share, the training data.|
|`load_model(filename, set=True)`|`PolyprobeModel`|Loads a probe model on to CPU with PyTorch's weights-only loader; pass `set=False` to load it without making it active. Only load files from sources you trust.|

#### `train()`

Trains label models using the configured datasets and components. Returns and activates the resulting `PolyprobeModel`. If the runner produces no model, returns `None` and leaves the active model as it was.

|Keyword argument|Type|Default|Description|
|---|---|---|---|
|`run_config`|`RunConfig`|Required|Runtime settings shared with evaluation.|
|`training_dataset_source_config`|`TrainingDatasetSourceConfig`|Required|Training datasets, labels, and split sampling targets.|
|`training_config`|`TrainingConfig`|Required|Registered components, probing layers, and training settings.|
|`description`|`str \| None`|`None`|Description for logs and the generated model.|
|`temp_dir`|`Path \| str \| None`|`None`|Directory for temporary activation data. Where `None`, the runner uses the system temporary location.|
|`plots_dir`|`Path \| str \| None`|`None`|Output directory for evaluation plots. Plotting requires the plot optional dependency group (`python -m pip install 'polyprobe[plot]'`).|

#### `evaluate()`

Evaluates the active model against the configured test datasets. It uses each label model's saved configuration and logs the results. For a given dataset and label model, it skips scoring when it finds no positive examples.

|Keyword argument|Type|Default|Description|
|---|---|---|---|
|`run_config`|`RunConfig`|Required|Runtime settings, including sampling seed, memory budget, and evaluation logging.|
|`evaluation_dataset_source_config`|`EvaluationDatasetSourceConfig`|Required|Test datasets, display labels, dataset source, and sampling target.|
|`description`|`str \| None`|`None`|Description for evaluation logs and plots.|
|`plots_dir`|`Path \| str \| None`|`None`|Output directory for plots. Plotting requires the plot optional dependency group (`python -m pip install 'polyprobe[plot]'`).|

If `plots_dir` is set, the top `RunConfig.max_heads_to_pool` individual head models are evaluated so the curve can be plotted; if it is `None`, only the individual head models up to the label model's selected pooling size are evaluated.

#### `plot(plots_dir, *, description=None)`

Writes evaluation curves for the active model using the model's existing evaluation data. Requires the `plot` optional dependency group (`python -m pip install "polyprobe[plot]"`)

|Parameter|Type|Default|Description|
|---|---|---|---|
|`plots_dir`|`Path \| str`|Required|The directory to which to write the plots.|
|`description`|`str \| None`|`None`|The description to use as the plot title; if `None`, the model's description is used.|

#### `inference_console()`

Reads text from standard input and prints findings from the active model.

|Parameter|Type|Default|Description|
|---|---|---|---|
|`recall_threshold_overrides`|`dict[str, int] \| None`|`None`|A dictionary from labels to thresholds. Each specified threshold must be a multiple of 5 up to 100; for example, a threshold of 30 means 'the logit above which the top 30% of positive index tuples in the test split scored'. For labels for which no threshold is specified, the threshold is used where the best F1 score was obtained for the test split. These thresholds determine only which findings are displayed for new sentences entered into the inference console; they do not affect probe training, model selection or reported average precision. By determining them, the test split serves as a calibration set for a fourth, independently supplied data source consisting of sentences entered ad hoc by the inference-console user. The dictionary may not specify labels for which there are no label models in the model.|
|`expand_subwords`|`bool`|`True`|Use the `_subword` label model, when present, to expand eligible findings to whole words. Findings that become identical after expansion are deduplicated, retaining the strictest threshold met. With `False`, ignore that label model.|
|`merge_adjacent_findings`|`bool`|`False`|Merge findings that match in every dimension except one, where their positions are adjacent.|
|`max_chars`|`int`|`500`|Maximum input length in characters.|

#### [registry](/polyprobe/registry.py)

`manager.registry` discovers canonical (built-in) implementations of the abstractions when instantiated: its `load_type(module_name, superclass)` helper imports Python modules in a category and collects concrete subclasses by their names in those modules. The plural getters below return live dictionaries. The singular getters take a name and return the corresponding class, which callers can then instantiate.

|Abstraction|List implementations|Look up one implementation|
|---|---|---|
|`Probe`|`get_probe_types()`|`get_probe_type(name)`|
|`ProbeComponent`|`get_probe_component_types()`|`get_probe_component_type(name)`|
|`Pooler`|`get_pooler_types()`|`get_pooler_type(name)`|
|`IndexTupleSelector`|`get_index_tuple_selector_types()`|`get_index_tuple_selector_type(name)`|
|`ArchitectureEncoder`|`get_architecture_encoder_types()`|`get_architecture_encoder_type(name)`|
|`Truther`|`get_truther_types()`|`get_truther_type(name)`|
|`Scorer`|`get_scorer_types()`|`get_scorer_type(name)`|
|`DatasetSource`|`get_dataset_source_types()`|`get_dataset_source_type(name)`|

Use `manager.registry.register(new_type)` to add a concrete implementation under its class name on that registry instance. External components must be registered before training or using a model that refers to them.  

### 4.2 Configuration classes

#### [`RunConfig`](/polyprobe/config.py)

Provides settings shared by `train()` and `evaluate()`, including document encoding, tensor memory, evaluation logging, and random sampling.

|Field|Type|Default|Description|
|---|---|---|---|
|`initial_document_encoding_batch_size`|`int`|`100`|Initial batch size to try when encoding document pieces for training, evaluation, or testing.|
|`specified_maximum_tensor_mebibytes`|`int \| None`|`None`|Maximum memory the process may attempt to allocate to tensors, in MiB. Where `None`, the runtime estimates the budget from available CPU or shared memory and, where applicable, CUDA memory.|
|`max_heads_to_pool`|`int`|`100`|Maximum number of top-ranked heads to include in pooled evaluation results.|
|`log_recall_percent_stats`|`bool`|`True`|Determines whether or not to log rank fraction and precision for each head at every available recall percentage.|
|`log_incorrect_examples`|`bool`|`True`|Determines whether or not to log the highest-scoring negative examples and lowest-scoring positive examples alongside evaluation statistics.|
|`max_wrong_examples_to_return`|`int`|`5`|Caps the positive and negative examples shown when incorrect-example logging is enabled.|
|`seed`|`int`|`4711`|Seed for sentence sampling and shuffling when creating the training, evaluation, and test splits.|
|`show_progress`|`bool`|`True`|Display `tqdm` progress bars.|

#### [`EvaluationDatasetConfig`](/polyprobe/config.py)

Identifies a single evaluation dataset and supplies a display label for outputs such as charts.

|Field|Type|Default|Description|
|---|---|---|---|
|`identifier`|`str`|Required|Dataset identifier. For a Universal Dependencies (UD) source, use a repository name such as `UD_English-EWT`.|
|`label`|`str`|Required|Display label, such as `"English"`.|

The exact lowercase labels `"train"`, `"dev"`, and `"test"` are reserved and raise `ValueError`.

#### [`EvaluationDatasetSourceConfig`](/polyprobe/config.py)

Groups evaluation datasets and configures the dataset source.

|Field|Type|Default|Description|
|---|---|---|---|
|`dataset_configs`|`list[EvaluationDatasetConfig]`|Required|Configurations for the datasets to evaluate.|
|`dataset_source_name`|`str`|`"UDDependency`<br>`CausalDatasetSource"`|Dataset source implementation to use.|
|`dataset_source_kwargs`|`dict[str, Any]`|`{}`|Keyword arguments for the dataset source constructor.|
|`num_test_sentences`|`int`|`500`|Number of test sentences to attempt to sample from each dataset. Extraction issues can reduce the actual count.|

Each dataset in an `EvaluationDatasetSourceConfig` must have a distinct display label.

#### [`TrainingDatasetSourceConfig`](/polyprobe/training/config.py)

Selects the training datasets and target dependency labels, and sets a sampling target for each split in each dataset.

|Field|Type|Default|Description|
|---|---|---|---|
|`dataset_identifiers`|`list[str]`|Required|Dataset identifiers. For Universal Dependencies (UD) sources, use repository names such as `UD_English-EWT` or `UD_Welsh-CCG`.|
|`labels`|`list[str]`|Required|Labels to train models for, such as `nsubj` and `obj`.|
|`dataset_source_name`|`str`|`"UDDependency`<br>`CausalDatasetSource"`|Dataset source implementation to use.|
|`dataset_source_kwargs`|`dict[str, Any]`|`{}`|Keyword arguments for the dataset source constructor.|
|`num_train_sentences_per_dataset`|`int`|`2000`|Training sentences to attempt to sample per dataset.|
|`num_dev_sentences_per_dataset`|`int`|`500`|Development sentences to attempt to sample per dataset.|
|`num_test_sentences_per_dataset`|`int`|`500`|Test sentences to attempt to sample per dataset.|

Extraction issues can cause sentences to be skipped, so a split may contain fewer sentences than requested.

#### [`TrainingConfig`](/polyprobe/training/config.py)

Chooses the registered components and sets optimisation, evaluation, and stopping parameters. All label models in a training run use the same registered components. To use different components for different labels, train separate models and then merge them.

|Field|Type|Default|Description|
|---|---|---|---|
|`probe_name`|`str`|`"LinearProbe"`|Registered probe.|
|`probe_kwargs`|`dict[str, Any]`|`{}`|Keyword arguments for the probe constructor.|
|`probe_component_names`|`tuple[str, ...]`|`("LeftKProbeComponent", "RightQProbeComponent", "RotQxRotKProbeComponent")`|Registered components used by the probe.|
|`pooler_name`|`str`|`"MeanPooler"`|Registered pooler.|
|`pooler_kwargs`|`dict[str, Any]`|`{}`|Keyword arguments for the pooler constructor.|
|`index_tuple_selector_name`|`str`|`"CausalCombinatorial`<br>`IndexTupleSelector"`|Registered index tuple selector.|
|`index_tuple_selector_kwargs`|`dict[str, Any]`|`{}`|Keyword arguments for the selector constructor.|
|`truther_name`|`str`|`"LastToLastTruther"`|Registered truther.|
|`truther_kwargs`|`dict[str, Any]`|`{}`|Keyword arguments for the truther constructor.|
|`scorer_name`|`str`|`"AveragePrecisionScorer"`|Registered scorer.|
|`scorer_kwargs`|`dict[str, Any]`|`{}`|Keyword arguments for the scorer constructor.|
|`learning_rate`|`float`|`0.0005`|Optimiser learning rate.|
|`weight_decay`|`float`|`1e-2`|Coefficient used to shrink weights at each step.|
|`max_epochs`|`int`|`100000`|Epoch limit even if training has yet to converge.|
|`start_layer`|`int`|`0`|Language model layer at which to start probing.|
|`end_layer`|`int \| None`|`None`|Language model layer at which to end probing. When `None`, the whole model is probed.|
|`evaluate_every_n_epochs`|`int`|`1000`|Number of epochs between evaluations.|
|`max_evaluations_without_improvement`|`int`|`3`|Number of evaluations without improvement that triggers stopping for a training batch.|
|`min_evaluation_delta`|`float`|`1e-5`|Minimum score change that counts as an improvement.|
|`min_pos_labels`|`int`|`50`|Minimum number of positive labels required to attempt label model generation.|
|`num_heads_to_log`|`int`|`5`|Number of highest-scoring heads to log for each label / order tuple before generating and evaluating label models.|


### 4.3 [Model classes](/polyprobe/model.py)

#### `PolyprobeModel`

Groups trained label models for one language model. 

|Field|Type|Default|Description|
|---|---|---|---|
|`lm_name`|`str`|Required|Hugging Face identifier of the language model, such as `"Qwen/Qwen3-4B"`.|
|`head_infos`|`list[tuple[int, int]]`|Required|Maps each head index to a `(layer_number, head_number)` pair. Layers without attention have no entries.|
|`label_models`|`list[PolyprobeLabelModel]`|Required|Trained models for individual label and order combinations.|
|`description`|`str \| None`|Required|User-supplied description, or `None` if none was supplied.|

#### `PolyprobeLabelModel`

Stores a trained probe for a single label and order. 

|Field|Type|Default|Description|
|---|---|---|---|
|`label`|`str`|Required|Label investigated by the probe.|
|`order`|`tuple[int, ...]`|Required|Direction of the relationship relative to the training token indices. For token indices `(4, 6)`, order `(0, 1)` means 4 points to 6, and `(1, 0)` reverses that direction.|
|`head_nums`|`list[int]`|Required|Indices into `PolyprobeModel.head_infos`, ranked by descending development score.|
|`weights`|`Tensor`|Required|Learned weights associated with the ranked `head_nums`. Their meaning depends on the probe components.|
|`trained_on_dataset_descriptions`|`set[tuple[str, str]]`|`set()`|A set of (dataset source, dataset identifier) tuples specifying the training datasets. Used to prevent a situation where train/dev/test splits are derived ad-hoc from a dataset source that does not have all three splits once at training time and then again during a later evaluation, which could lead to test data becoming polluted with train or development data. Some older persisted models lack this field, but none of them were trained with datasets that are affected by the issue.|
|`num_head_results_to_pool`|`int`|`0`|Number of leading heads whose pooled results scored best on the development split. Zero indicates that the pooling size has yet to be established.|
|`test_evaluation`|`PolyprobeLabelEvaluation`|Required|Stored test evaluation, pooling the results from `num_head_results_to_pool` heads.|
|`unpooled_evaluation_scores`|`dict[DatasetSourceUsage, list[float]]`|`{}`|Per-split scores for individual heads, in `head_nums` order.|
|`pooled_evaluation_scores`|`dict[DatasetSourceUsage, list[float]]`|`{}`|Per-split scores for successive prefixes of the ranked heads. Entry at index `i` pools the first `i + 1` heads.|
|`num_positive_index_tuples`|`dict[DatasetSourceUsage, int]`|`{}`|Count of positive index tuples by split.|
|`positive_prevalences`|`dict[Literal["train", "dev", "test"], float]`|`{}`|Fraction of index tuples that are positive by split.|

All fields below are required. Each constructor argument dictionary has type `dict[str, Any]`. Register any external implementations again before using the saved model for inference.

|Component|Name field|Constructor argument field|
|---|---|---|
|Probe|`probe_name`|`probe_kwargs`|
|Probe components|`probe_component_names`|—|
|Pooler|`pooler_name`|`pooler_kwargs`|
|Index tuple selector|`index_tuple_selector_name`|`index_tuple_selector_kwargs`|
|Scorer|`scorer_name`|`scorer_kwargs`|
|Truther|`truther_name`|`truther_kwargs`|

Each name field is a `str` except `probe_component_names`, which is a `list[str]`.

Note that `head_nums`, `weights` and `num_head_results_to_pool` can be altered on a loaded label model to allow evaluation configurations that are not supported by the public APIs.

#### `PolyprobeLabelEvaluation`

Stores evaluation metrics and diagnostics. Precision, recall, F1, and rank fractions are stored as fractions. The recall maps use integer percentage keys such as `80`.

|Field|Type|Default|Description|
|---|---|---|---|
|`num_index_tuples`|`int`|Required|Total ground-truth index tuples, including positives and negatives.|
|`num_positive_index_tuples`|`int`|Required|Ground-truth positive index tuples.|
|`best_f1`|`float`|Required|Highest F1 achieved across thresholds.|
|`precision_at_best_f1`|`float`|Required|Precision at the best-F1 threshold.|
|`recall_at_best_f1`|`float`|Required|Recall at the best-F1 threshold.|
|`best_f1_rank_fraction`|`float`|Required|Fraction of all tuples predicted positive at the best-F1 threshold.|
|`roc_auc`|`float`|Required|Area under the ROC curve, summarising how well logits rank positives above negatives.|
|`normalized_median_positive_rank_score`|`float`|Required|Rank-based separation score derived from the median positive rank. Tied scores receive their average rank. For an even number of positives, it averages the two middle positive ranks.|
|`average_precision`|`float`|Required|Sum the precision at each distinct score threshold weighted by the increase in recall at that threshold. Predictions with tied scores enter together.|
|`threshold_at_best_f1`|`float`|Required|Logit threshold that achieves the best F1.|
|`threshold_by_recall_percent`|`dict[int, float]`|Required|Logit threshold for each recorded recall percentage.|
|`rank_fraction_by_recall_percent`|`dict[int, float]`|Required|Fraction of all tuples retrieved at each recorded recall percentage.|
|`precision_by_recall_percent`|`dict[int, float]`|Required|Precision at each recorded recall percentage.|
|`head_nums`|`list[int]`|`[]`|Indices of the evaluated heads; the default empty list is only used during generation.|
|`epoch`|`int`|`-1`|Stopping epoch for a single-head training evaluation, or `-1` if this instance relates to more than one head.|
|`score`|`float`|`-1.0`|Score assigned to the evaluation, or `-1` if none has yet been assigned.|
|`highest_scoring_non_labelled_log_lines`|`list[str]`|`[]`|Diagnostics for the highest-scoring negative tuples.|
|`lowest_scoring_labelled_log_lines`|`list[str]`|`[]`|Diagnostics for the lowest-scoring positive tuples.|

### 4.4 Externally implementable abstractions

#### [`ArchitectureEncoder`](/polyprobe/architecture_encoders/architecture_encoder.py)

An architecture encoder extracts activations from a TransformerLens `ActivationCache`. Its constructor takes a `TransformerBridge` and reads the head count and head width from the bridge configuration.

|Method|Behaviour|
|---|---|
|`stack_heads(cache, activation_type, stop_at_layer)`|Stack vector activations such as `k`, `q`, `v`, `rot_k`, `rot_q`, or `z` as `[heads, tokens, dim]`.|
|`stack_attention_matrix(cache, activation_type, stop_at_layer)`|Stack `attn_scores` or `pattern` as `[heads, attending_tokens * attended_tokens]`.|
|`get_head_infos()`|Return a `(layer_number, head_number)` pair for each head index. Layer numbers can be noncontiguous when some layers have no attention.|
|`is_activation_type_supported(activation_type)`|Optional class method. Report whether the encoder can provide the activation type.|

#### [`DatasetSource`](/polyprobe/training/dataset_sources/dataset_source.py)

The constructor receives `(lm_encoder, seed, kwargs)`. A source converts gold or silver data into labelled `DocumentPieceList` objects. A labelled training token can map to a range of language model (LM) tokens. The truther decides how to use that range when assigning truth values.

The base class combines and shuffles splits from multiple datasets for training. For evaluation it requests the test split only from a single dataset.

|Method|Behaviour|
|---|---|
|`get_dataset(dataset_identifier, num_train_sentences, num_dev_sentences, num_test_sentences, labels, trained_on_dataset_descriptions)`|Return train, dev, and test splits in that order. Counts are sentence sampling targets. Return `None` for splits requested with a count of zero. `trained_on_dataset_descriptions` is a set of (dataset source, dataset identifier) tuples specifying the datasets on which the model being evaluated was trained; it only contains elements when the method is called from `get_test_dataset()`; where an implementation derives train/dev/test splits itself, it must ensure that sentences that end up in one split on one occasion cannot end up in another split on another occasion, and raise an exception if this cannot be guaranteed.|

#### [`IndexTupleSelector`](/polyprobe/index_tuple_selectors/index_tuple_selector.py)

|Method|Behaviour|
|---|---|
|`get_index_tuples(piece, arity)`|Return a tensor shaped `[num_candidates, arity]` with one unique candidate per row. Each entry is a zero-based LM-token index within the document piece.|

#### [`Truther`](/polyprobe/training/truthers/truther.py)

A truther turns annotations into positive and negative examples for a particular label and order. It can also exclude candidates by removing them from the returned tensor.

|Method|Behaviour|
|---|---|
|`check_label_and_order(label, order)`|Declare support for a label and order combination by returning normally; raise `ValueError` for unsupported combinations.|
|`get_truths_impl(piece, index_tuples, training_labels, candidate_to_row)`|Return `(truths, retained_index_tuples)`. `candidate_to_row` is a mapping from candidate tuples to their row indices in the supplied index_tuples tensor, before any candidates are removed.|

- The base `get_truths()` method builds the lookup and invokes the hook.
- Return a boolean tensor shaped `[num_retained]` alongside the retained tuples shaped `[num_retained, arity]`. 
- Keep both outputs on the input tensor's device, preserve the original row order, and align each truth value with its retained row. `True` marks a positive, `False` marks a negative, and dropped rows are excluded from training and evaluation.

#### [`ProbeComponent`](/polyprobe/probe_components/probe_component.py)

A probe component extracts part of the material for probing from an `ActivationStore`. The probe concatenates probe components along the final axis.

|Method|Behaviour|
|---|---|
|`get_output_dimension(activation_store)`|Return the last-dimension width.|
|`get_element_size(activation_store)`|Return the last-dimension element size in bytes.|
|`get_required_activation_types()`|Class method returning the set of activations with which the language-model encoder must supply the probe component.|
|`build_output(activation_store, index_tuples_list, heads)`|Return a CPU tensor shaped `[num_heads, total_num_index_tuples, vector_size]` with independent storage. Use the supplied head order and concatenate tuple rows in document-piece order.|
|`check_arity(arity)`|Optional class method. Check whether the component supports the requested tuple arity.|
|`check_lm_architecture(lm_architecture)`|Optional class method. Call the base implementation, then check whether the component supports the architecture.|

#### [`Probe`](/polyprobe/probes/probe.py)

A probe is a PyTorch module that maps each head and candidate tuple to a logit. Its constructor receives components, heads, head metadata, and the device, with optional saved `weights` and initialisation `seed`. Head selection can be a list of indices or a half-open `(start, end)` range. The base `build_input()` concatenates component outputs and creates or checks weights.

|Method|Behaviour|
|---|---|
|`create_weights(input_dim)`|Create an `nn.Parameter` for the required feature width.|
|`check_weights(input_dim)`|Check existing weights against the required feature width.|
|`forward(inputs)`|Map `[num_heads, total_num_index_tuples, vector_size]` to logits shaped `[num_heads, total_num_index_tuples]`.|

#### [`Pooler`](/polyprobe/poolers/pooler.py)

|Method|Behaviour|
|---|---|
|`reduce_impl(logits, num_head_results)`|Combine the first `num_head_results` rows of a head-by-candidate logit tensor into one logit per candidate. The input can contain additional heads.|
|`get_max_num_head_results()`|Optional. Return the maximum number of heads this pooler supports.|
|`reduce_all_prefixes_impl(logits)`|Optional. Return one row per supported nonempty prefix, with row `i` pooling the first `i + 1` heads. The default calls `reduce()` for each prefix, which will provide correct output but may be inefficient.|

#### [`Scorer`](/polyprobe/scorers/scorer.py)

|Method|Behaviour|
|---|---|
|`get_score_label()`|Class method. Return the metric name for logs or plots.|
|`score_label_evaluation_impl(label_evaluation)`|Assign a float to `label_evaluation.score` in place. Higher scores indicate better predictive performance.|
|`format_score(score)`|Optional class method override. The default formats the score as a percentage.|

The base `score_label_evaluation()` returns the assigned score.

### 4.5 Canonical implementations of abstractions

#### <u>[`ArchitectureEncoder`](/polyprobe/architecture_encoders/architecture_encoder.py)s</u>

##### [`GQAAttentionArchitectureEncoder`](/polyprobe/architecture_encoders/gqa.py)

Encoder for standard full attention and grouped-query attention (GQA) architectures.

Assumes:
- Attention hooks use TransformerLens's standard tensor layouts.
- All transformer layers contain conventional attention.
- K/V heads can be expanded to query heads using GQA.

Note that this architecture encoder is used for the [Cohere2](https://github.com/TransformerLensOrg/TransformerLens/blob/a8bc19e7579713a240212c8b0b0e5c3f4e91a255/transformer_lens/model_bridge/supported_architectures/cohere.py) architecture, where rot_k and rot_q tensors are output at all heads but are only actually rotated as well as normalised on RoPE layers; there are also NoPE layers, where the tensors are normalised but not rotated.

##### [`OPTArchitectureEncoder`](/polyprobe/architecture_encoders/opt.py)

Supports models such as `facebook/opt-125m`. This is a good test for a model whose tokenizer adds a BOS token at the beginning of the stream as well as for one that does not use RoPE.

##### [`Qwen3_5ArchitectureEncoder`](/polyprobe/architecture_encoders/qwen3_5.py)

The Qwen3.5 architecture combines Gated DeltaNet linear attention with standard gated softmax attention in a 3:1 ratio, meaning that only every fourth layer is accessible to analysis by Polyprobe.

#### <u>[`DatasetSource`](/polyprobe/training/dataset_sources/dataset_source.py)s</u>

##### [`UDDependencyCausalDatasetSource`](/polyprobe/training/dataset_sources/ud_dependency_dataset_source.py)

Extracts train/dev/test lists of document pieces from a Universal Dependencies (UD) repository,
which must already have been cloned to the local machine, and labels them with the
specified syntactic dependencies.

Where a UD repository has separate train, development and test files corresponding to each requested dataset split, the lists of document pieces are extracted from the corresponding files; where at least one requested split file is absent, the available files are pooled and new train,  development and test splits are sampled from the combined data. Polyprobe will not allow such sampling when evaluating a model on a dataset that was originally used to train that model, because this would risk sentences that were in the original train or development split leaking into the new test split; users are responsible for keeping treebank revisions consistent over time, which would be another potential source of leakage between splits.

This dataset source is intended for use with causal language models: it generates training labels where the second training token index is never less than the first training token index; the distinction between head-first and head-last dependencies is captured by the order.

It has three additional initialisation parameters:

- `location` (`str`, required): the path to the parent directory under which the Universal Dependencies repositories have been checked out;
- `max_tokens` (`int`, optional): the maximum number of Universal Dependencies tokens (including multiword-token entries and empty nodes) that a sentence may have to be accepted for use by Polyprobe; if no max_tokens is specified, 200 is used as a default value; 
- `use_enhanced_ud` (`bool`, optional): if True, dependencies are taken from the enhanced-UD "deps" column instead of "head"/"deprel". Only dependencies whose endpoints map to distinct aligned surface training tokens are retained. Empty nodes and all dependencies involving them are excluded.

#### <u>[`IndexTupleSelector`](/polyprobe/index_tuple_selectors/index_tuple_selector.py)s</u>

##### [`CausalCombinatorialIndexTupleSelector`](/polyprobe/index_tuple_selectors/causal_combinatorial.py)

Returns all index tuples of the specified arity that combine the token indices within the document piece where indices further left are not greater than indices further right, i.e.

For `arity == 1`: `(i,)`

For `arity == 2`: `(i, j)` where `i <= j`

For `arity == 3`: `(i, j, k)` where `i <= j <= k`

#### <u>[`Truther`](/polyprobe/training/truthers/truther.py)s</u>

##### [`AllToAllTruther`](/polyprobe/training/truthers/direct.py)

Each labelled training token within a labelled tuple corresponds to n language-model tokens. Here index tuples are labelled positive for all combinations of language-model tokens within all training tokens.

e.g. if there is a relationship between language-model tokens `(2, 3)` and language-model tokens `(6, 7)`, the positive index tuples will be `(2, 6)`, `(2, 7)`, `(3, 6)` and `(3, 7)`.

##### [`LastToLastTruther`](/polyprobe/training/truthers/direct.py)

Each labelled training token within a labelled tuple corresponds to n language-model tokens. Here a single index tuple is labelled positive connecting the rightmost language-model tokens corresponding to each training token.

e.g. if there is a relationship between language-model tokens `(2, 3)` and language-model tokens `(6, 7)`, the single positive index tuple will be `(3, 7)`.

##### [`LastToAllTruther`](/polyprobe/training/truthers/direct.py)

Each labelled training token within a labelled tuple corresponds to n language-model tokens. Here index tuples are labelled positive including only the rightmost language-model token corresponding to the rightmost training token but all language-model tokens corresponding to each training token further left. This truther is available for all arities but is only likely to make sense when `arity == 2`.

e.g. if there is a relationship between language-model tokens `(2, 3)` and language-model tokens `(6, 7)`, the positive index tuples will be `(2, 7)` and `(3, 7)`.

##### [`AllToLastTruther`](/polyprobe/training/truthers/direct.py)

Each labelled training token within a labelled tuple corresponds to n language-model tokens. Here index tuples are labelled positive including all language-model tokens corresponding to the rightmost training token but only the rightmost language-model token corresponding to each training token further left. This truther is available for all arities but is only likely to make sense when `arity == 2`.

e.g. if there is a relationship between LM tokens `(2, 3)` and LM tokens `(6, 7)`, the positive index tuples will be `(3, 6)` and `(3, 7)`.

##### [`DirectTruther`](/polyprobe/training/truthers/direct.py)

The abstract superclass of `AllToAllTruther`, `LastToLastTruther`, `LastToAllTruther` and `AllToLastTruther`. Has an instantiation parameter `neutralize`: if `True`, index tuples corresponding to a labelled tuple but not marked as true are removed, unless another label marks them as positive; if `False`, index tuples corresponding to a labelled tuple but not marked as true are retained as false. The distinction is moot for `AllToAllTruther` because all index tuples corresponding to a labelled tuple are marked as true anyway.

##### [`SubwordTruther`](/polyprobe/training/truthers/subword.py)

The subword truther, which must be used with the magic-value label `_subword`, labels an index pair as true when the lefthand language-model token immediately precedes the righthand token and both belong to the same `MatchedTrainingToken`. It is used to generate a model capable of reconstructing whole words from their constituent tokens. Such a model is recognised and treated specially by the inference console and greatly increases its user-friendliness by allowing the whole words between which relationships occur to be shown rather than merely constituent language-model tokens.

 ##### [`RandomTruther`](/polyprobe/training/truthers/random.py)

The random truther is used for experimental controls. However many positive training labels there are in the genuine training data, a corresponding number of index tuples are sampled randomly and marked as true. This generates a baseline corresponding to `LastToLastTruther`. The seed, piece text, and identifier determine a repeatable permutation for a fixed candidate list on the same backend. Note that a significant selection effect remains (see [1.3](#13-methodological-notes)).
    
#### <u>[`ProbeComponent`](/polyprobe/probe_components/probe_component.py)s</u>

##### [`LeftKProbeComponent`](/polyprobe/probe_components/index_pair.py)

Requires `arity == 2`; returns the key vector of the lefthand token.

##### [`RightQProbeComponent`](/polyprobe/probe_components/index_pair.py)

Requires `arity == 2`; returns the query vector of the righthand token.

##### [`LeftVProbeComponent`](/polyprobe/probe_components/index_pair.py)

Requires `arity == 2`; returns the value vector of the lefthand token.

##### [`RightVProbeComponent`](/polyprobe/probe_components/index_pair.py)

Requires `arity == 2`; returns the value vector of the righthand token.

##### [`LeftRotKProbeComponent`](/polyprobe/probe_components/index_pair.py)

Requires `arity == 2`; returns the rotated key vector of the lefthand token.

##### [`RightRotQProbeComponent`](/polyprobe/probe_components/index_pair.py)

Requires `arity == 2`; returns the rotated query vector of the righthand token.

##### [`QxKProbeComponent`](/polyprobe/probe_components/index_pair.py)

Requires `arity == 2`; returns the Hadamard product of the query vector of the righthand token and the key vector of the lefthand token.

##### [`RotQxRotKProbeComponent`](/polyprobe/probe_components/index_pair.py)

Requires `arity == 2`; returns the Hadamard product of the rotated query vector of the righthand token and the rotated key vector of the lefthand token.

##### [`AttnScoresProbeComponent`](/polyprobe/probe_components/index_pair.py)

Requires `arity == 2`; returns the attention score with which the righthand token attends to the lefthand token.

#### <u>[`Probe`](/polyprobe/probes/probe.py)s</u>

##### [`LinearProbe`](/polyprobe/probes/linear.py)

A probe that performs logistic regression (no hidden layers).

##### [`DenseFeedForwardProbe`](/polyprobe/probes/neural.py)

A probe with a configurable number of hidden layers of constant width, specified via the initialisation parameter `hidden_layer_shape`: a `(num_layers, width)` tuple.

#### <u>[`Pooler`](/polyprobe/poolers/pooler.py)s</u>

##### [`PassthroughPooler`](/polyprobe/poolers/passthrough.py)

Use this pooler to select the first head. The input may contain logits from several heads. `reduce(logits, 1)` returns the first row as a one-dimensional tensor, so only that head’s logits are needed during inference. Requesting two or more heads raises `ValueError`.

##### [`MeanPooler`](/polyprobe/poolers/mean.py)

Returns the mean logit from each list of probe results generated at different heads during processing of the same index tuple.

##### [`MaxPooler`](/polyprobe/poolers/max.py)

Returns the maximum logit from each list of probe results generated at different heads during processing of the same index tuple.

#### <u>[`Scorer`](/polyprobe/scorers/scorer.py)s</u>

##### [`AveragePrecisionScorer`](/polyprobe/scorers/average_precision.py)

Scores according to average precision (AP), which summarises the precision–recall curve as the weighted sum of precision values at distinct score thresholds, with each value weighted by the increase in recall from the preceding threshold.

##### [`F1Scorer`](/polyprobe/scorers/f1.py)

Scores according to the maximum F1 achieved over the evaluated score thresholds.

##### [`ROCAUCScorer`](/polyprobe/scorers/roc-auc.py)

Scores according to ROC-AUC, i.e. the fraction of all positive–negative index-tuple pairs for which the model assigns a higher logit to the positive tuple, with ties counting as half a correctly ordered pair. Higher ROC-AUC values indicate better ranking.

## 5. Training a new model

The example script [train.py](/examples/train.py) shows how to train a new model. Note that model training is not feasible without an accelerator — either a GPU or, on Apple hardware, MPS (see [3.3](#33-accelerators-cuda--mps)). To generate the example model used in [2](#2-getting-started), clone `UD_English-EWT`, set `UNIVERSAL_DEPENDENCIES_DIR` to its parent directory, set `OUTPUT_DIR` to some existing directory, and run the script with the predefined configuration parameters: the log files, the model itself and the plots will all be saved to the directory specified as the value of `OUTPUT_DIR`. The log files will contain the 'error analyses' described in [1.3](#13-methodological-notes); it was not possible to reproduce them within the repository because of copyright restrictions relating to the analysed sentences. The script as it stands will also include the 'error analyses' in the persisted model unless you set [`save_incorrect_examples=False`](#model-lifecycle)

Feel free, referring to [4](#4-api-reference), to change any of the parameters to generate something new. Readers are especially encouraged to change the language model being probed, since the reasons for choosing Qwen3-4B, which are explained below, are largely irrelevant if you train a model for your own use and do not intend to publish the results. You can try any of the four models listed below or any other model with one of the supported [architectures](#architectureencoders), or indeed implement and [pass in](#41-manager) your own architecture encoder to cover any other architecture. 

The four models with which I have tested Polyprobe were evaluated on the same 500 English EWT sentences, containing 431 subject-before-head pairs and 251 head-before-object pairs. Each tokenizer divides those sentences into tokens differently, so both the total number of candidate pairs and the number of positive subword pairs vary by model:

|Model|Candidate token pairs|`nsubj (0, 1)` positives|`obj (1, 0)` positives|`_subword (0, 1)` positives|
|---|---:|---:|---:|---:|
|Tiny Aya|85,484|431 (0.5042%)|251 (0.2936%)|1,010 (1.1815%)|
|OPT-125m|86,915|431 (0.4959%)|251 (0.2888%)|1,082 (1.2449%)|
|Qwen3-4B|87,998|431 (0.4898%)|251 (0.2852%)|1,290 (1.4659%)|
|Qwen3.5-4B|87,068|431 (0.4950%)|251 (0.2883%)|1,257 (1.4437%)|

The table below compares head breadth and test-set average precision for each model; I measured training time on an NVIDIA GeForce RTX 4080 with 16 GB of memory:

|Model|Author|Head breadth / test-split average precision for `nsubj (0, 1)`|Head breadth / test-split average precision for `obj (1, 0)`|Head breadth / test-split average precision for `_subword (0, 1)`|Total training time (hours)|Notes|
|---|---|---|---|---|---|---|
|[Tiny Aya](https://huggingface.co/spaces/CohereLabs/tiny-aya)|Cohere Labs|7 / 83.37%|11 / 86.46%|6 / 99.79%|67|Tiny Aya is an obvious choice for investigating cross-linguistic transferability because balanced performance across languages was an [explicit training goal](https://docs.cohere.com/docs/tiny-aya). It is unclear under the license terms whether or not publishing probes trained on Tiny Aya would be permissible; the model is also gated on Hugging Face, meaning users have to sign up.|
|[OPT-125m](https://huggingface.co/facebook/opt-125m)|Facebook|11 / 78.43%|7 / 79.48%|7 / 97.05%|17|English is the sole officially supported language. It is unclear under the license terms whether or not publishing probes trained on OPT-125m would be permissible.|
|[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)|Alibaba Cloud|18 / 82.28%|13 / 83.57%|7 / 99.63%|226|Used for the public model because the license and model access are friendliest.|
|[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)|Alibaba Cloud|18 / 76.40%|23 / 75.91%|8 / 85.01%|37|Only every fourth layer uses full attention and is hence amenable to probing by Polyprobe; the relatively low average-precision figures might be because Polyprobe is unable to observe the other linear-attention layers. Included mainly to demonstrate that Polyprobe can handle models with linear-attention layers.|

## 6. Areas for further research

### 6.1 Current research

I am currently researching the following areas and hope to publish a paper on them in early 2027:

- possible explanations for probe 'errors' (see [above](#13-methodological-notes)), where these suggest a language model is interpreting a grammatical relationship differently from the way it has been used to label Universal Dependencies data;
- where two or more individual-head models contribute significantly to a pooled model, possible characterisations of the grammatical relationship subtypes that each one is capturing;
- the extent to which the same heads are associated with the same grammatical relationships across different languages, and especially the influence of [basic word order](#the-role-of-basic-word-order) on this;
- any correspondences between the genealogical relationships of languages and the groups of heads associated with those languages;
- the possibility that training a single model on data from multiple languages, by reducing the role of associated noise specific to the individual languages, might yield a "purer" model that concentrates more exclusively on the grammatical relationship, perhaps with a lower [head breadth](#13-methodological-notes);
- situations where a probe trained on multiple languages from a given language family can recover grammatical relationships for a low-resource language from the same family that was not intentionally included in the language model's training data.

### 6.2 Possible future research

The following are not areas I am currently pursuing, but seem ripe for further research:

- investigating the residual stream as well as head vectors;
- training the per-head probes jointly using a loss computed from their pooled outputs.

## 7. Contributing to Polyprobe

To install Polyprobe for development, install it using pip 25.1 or later:

```bash
python -m pip install -e '.[plot]' --group dev
```

To run all tests from the `polyprobe` root directory:

```bash
python -m pytest tests
```

To run only those tests that do not require you to have downloaded the relevant models from Hugging Face:

```bash
python -m pytest tests -m "not model"
```

CI is configured to run tests that do not require language-model downloads on Ubuntu with Python 3.11–3.14 and on macOS and Windows with Python 3.13. All jobs install PyTorch from the CPU wheel index, and the workflow defines no dedicated CUDA or MPS jobs.

For bug reports and feature requests, please use [GitHub Issues](https://github.com/richardpaulhudson/polyprobe/issues).
