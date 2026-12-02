# <p align="center"> Bayesian Uncertainty and Surprise for Prioritizing Local Causal Investigations in Anti-Money Laundering (exploratory study) </p>

##### <p align="center"> [Juan Montenegro](https://github.com/juananmonte), Author<sup>1</sup> Guatemala City, Guatemala; <br>
#
This  exploratory study uses a Synthetic Data-Generating Process (DGP) to test whether Bayesian uncertainty and surprise can help decide which account periods to investigate when only a limited number of  observations can be reviewed (limited budget). A Bayesian Hidden Markov Model (BHMM) estimates the probabilities of hidden AML states. Then, uncertainty and surprise scores are measured in order to prioritize investigation windows of accounts to investigate. After that, local causal discovery is used on those periods to identify potential causal relationships among observed variables. 

The following questions helps understand why the discussed methods were used:

- **Bayesian HMM:** What latent AML state might an account be in and how uncertain the model is about that state and how surprised is the model about a prediction?
- **Routing**: With a limited investigation budget (observations reviewed), which account windows should be prioritized for investigation?
- **Causal discovery**: What possible relationships exist between the observed variables in those selected windows?

In other words, can these discovered relationships help explain the mechanisms associated with latent AML behaviour?


## Project Organization

```
├── LICENSE            <- MIT license
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- Description of t
├── data
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The datasets for modeling.
│   └── raw            <- The original result of DGP.
│
├── docs               <- Extra information regarding the DGP, HMM, Routing and Causal Inference
|
├── models             <- Trained HMM models
│
├── notebooks          <- Jupyter notebooks for GDP, preprocessing, HMM, Routing and Causal Inference. 
│                         These are alternative and interactive ways to understand how the paper works.
|
├── pyproject.toml     <- Project configuration file with package metadata for
│                         aml_working_paper and configuration for tools
│
├── reports            <- Generated analysis as HTML, PDF, images, etc.
│   ├── figures        <- Generated graphics and figures from the pape
│   └── runs           <- The results from executing the "uv run" command from "reproducing experiments" section
│
└── aml_working_paper   <- Source code (structured pipeline, 5 modules)
    ├── __init__.py             <- Makes aml_working_paper a Python module
    ├── config.py               <- Store useful variables and configuration
    |
    |── simulation              <- Contains the code necessary to preprocess the simulated data      
    │   ├── __init__.py         <- files to make the functions in .py files into modules
    │   └── equations.py        <- Contains the functions necessary to create the observable and hidden variables
    |   └── states.py           <- Functions to calculate the AML state changes
    |
    ├── data                    <- Contains the code necessary to preprocess the simulated data
    |   ├── __init__.py         
    |   └── preprocess.py       <- Contains functions for spliting, transforming and building sequences of data
    |
    ├── models                  <- Model training
    │   ├── __init__.py
    │   └── bayes_hmm.py        <- Build the Hidden Marko Model and it's necessary steps (ex: forward step)
    |   └── labelswitch.py      <- Fix the order of the predicted labels so they match their correct aml state
    |
    ├── routing                 <- Generate the candidate investigation windows
    │   ├── __init__.py
    │   └── routing.py              <- calculate uncertainty and surprise. Generate the routing dataframe.
    |   └── routing_investigate.py  <- Obtain candidate windows and assign a score based on a certain strategy
    |
    └── Causal                  <- Scripts necessary to find the relationships between observable variables
        ├── __init__.py
        └── discovery_data.py   <- Make a dataframe from the selected windows obtained by routing
        └── discovery.py        <- define PC and FCI algorithms
        └── evaluation.py       <- Obtain the different metrics to evaluate PC/FCI results
        └── ground_truth.py     <- Define how the observable and latent variables truly interact with each other
        └── local_sample.py     <- Extract original observations for selected investigation windows.
```


--------

# Research Context

Machine learning models are used in Anti-Money Laundering (AML) systems to identify suspicious transactions and/or unusual account behavior. Nonetheless, these approaches focus on obtaining predictions of possible risk behaviours, risk scores or anomaly scores. These predictions are limited regarding the actual patterns that created an alert. For example, an anomaly detection model such as Isolation Forest can identify unusual observations, but its anomaly score does not establish whether an account is involved in money laundering or explain the relationships among the analyzed variables.

Bayesian models offer an alternative by allowing beliefs to be updated as new evidence becomes available. In particular, Hidden Markov Models (HMMs) can represent changes in latent states over time. Their predicted probabilities can be used to calculate uncertainty and surprise, providing additional information beyond a single score. Yet, these metrics do not directly establish the causal mechanisms responsible for suspicious behavior. 

Therefore, this study explores whether Bayesian uncertainty and surprise can be used to prioritize windows for further causal investigation under a limited investigation budget. By combining Bayesian predictions with local causal discovery algorithms, the proposed framework investigates whether uncertainty/surprise prioritization can improve the recovery of causal relationships among observed variables compared to random selection.

# Research Question

**Can Bayesian AML-state uncertainty and surprise help prioritize account-level time windows for local causal investigation, improving causal structure recovery under a limited investigation budget?**

### Key Definitions

- **Investigation budget:** The maximum number of observation windows that can be selected for local causal analysis.
- **Uncertainty:** A measure of how unsure the Bayesian model is about which latent AML state an account occupies.
- **Surprise:** A measure of how unexpected an observation is according to the model's estimated probabilities.
- **Causal structure recovery:** The identification of relationships among observed variables, evaluated against the ground truth graph using precision, recall, and F1-score. This does not imply complete causal mechanism recovery or estimation of causal effects.

--------

# Methodology

The experiment consists of five stages:

1. **Synthetic Data Generation Process:** Simulate account trajectories with latent AML states and the following observed variables:
    - Economic context
    - Account exposure
    - Structuring score
    - Cross-border ratio
    - Transaction volume. 
2. **Bayesian state estimation:** Use a Bayesian Hidden Markov model to the observed account values. Posterior draws are aligned with label switching before calculating state probabilities and routing scores.
3. **Investigation selection:** Score candidate observation windows using uncertainty about the latent state, predictive surprise, or a combination of both. Each strategy selects windows under the same investigation budget.
4. **Local causal discovery:** Apply the PC algorithm to the observations associated with the selected windows to estimate relationships among the observed variables.
5. **Evaluation:** Compare the recovered graph structure with theground truth structure using precision, recall, and F1. Compare the routing strategies against random selection and examine variability across different random seeds and budgets .


The Bayesian model guides where to investigate

The causal discovery estimates local graph structure. 

Uncertainty and surprise serve as selection criteria (they are not evidence of a causal relationship).

# Main results

The configuration used for these results were (in `configs/experiment.tom`) :  
  
- seed = 42
- n_accounts = 1000
- periods = 1000
- budget = 20
- draws = 500
- tune = 500
- chains = 6
- cores = 6
- target_accept = 0.9
- random_repeats = 50
- causal_alpha = 0.05
- causal_methods = ["PC", "FCI"]

Results:

| Strategy    | TP | FP | FN | Precision | Recall | F1-score |
|-------------|----|----|----|-----------|--------|----------|
| Uncertainty | 3  | 2  | 1  | 0.600     | 0.750  | 0.667    |
| **Surprise**| 4  | 2  | 0  | 0.667     | 1.000  | **0.800**|
| Combined    | 3  | 1  | 1  | 0.750     | 0.750  | 0.750    |
| Random      | 3  | 1  | 1  | 0.750     | 0.750  | 0.750    |

Table 1: Causal discovery performance across routing strategies under a fixed investigation budget of 20 observation windows. Surprise-based routing achieves the highest F1-score (0.800) and recall (1.000) in this experiment. Results are preliminary and do not establish consistent superiority over random selection.

# Main conclusions so far

- **Bayesian uncertainty and surprise provide a plausible methodology for prioritizing local causal investigations.** The proposed framework demonstrates how posterior information from a Bayesian Hidden Markov Model can help guide the selection of observation windows under a limited investigation budget and find causal relationships of the observed variables with local causal discovery.

- **Surprise-based strategy shows promising preliminary results for causal structure recovery.** Surprise-based routing achieved the highest F1-score (0.80) and recall (1.00), outperforming uncertainty-based (F1: 0.67), combined (F1: 0.75), and random routing (F1: 0.75). These results suggest that unexpected observations may contain useful information for causal structure discovery, although further experiments are needed to establish whether this advantage is consistent.

- **Bayesian prioritization does not guarantee better causal structure recovery.** Despite the promising results, The performance differences among routing strategies demonstrate that uncertainty and surprise are not significantly better for causal discovery. The results highlight the importance of evaluating investigation strategies against appropriate baselines rather than assuming that higher Bayesian uncertainty leads to more informative causal investigations.

# Limitations

Due to the nature of this being an exploratory stury, there are several limitations:

1. **Synthetic data** The synthetic dataset used deos not capture the full complexity of real financial activity. Results do not establish proper convincing results on a real AML dataset.
2. **Model assumptions:** The BHMM is trained on a simplified representation of transactional activity. The BHMM can use past information indirectly, but its transition model does not explicitly represent a rule in regard to this past information. A simplified model like this. may treat emission indicators as conditionally independent once the hidden state is known.But in reality, they might remain related even within the same state which in turn can give misleading metrics.
3. **Local sample size and selection:** Window size and selection could affect the observations available for causal discovery. If only windows with the highest surprise score get selected, only periods with most sudden transaction changes will be investigated. This could be good for detecting anomalies but it could possibly not give enough data for proper causal discovery.
4. **Causal discovery assumptions:** The observations are sequences of account activity. Standard PC does not  account for the order of observations or their temporal dependence. If temporal observations are treated as independent one, the conditional independence tests may become unreliable.
5. **Scope of evaluation:** Causal discovery doen not establish that the complete causal mechanisms have been recovered or that all causal effects have been identified.
6. **Investigation budget:** The budget is represented by the number of selected windows when in reality, analysts take hours to investigate. Therefore, budget has to represent the operational time cost instead of units.

--------

# Future Work

1. Focus on strengthening the experimental steps of this exploratory study. This would involve evaluating multiple data-generating processes, testing alternative investigation-window strategies (for example: adaptive observation windows), and examining why  surprise sometimes performs better than uncertainty.
2.  Apply  dynamic Bayesian models and temporal causal discovery methods (ex: PCMCI). Additionally, investigate whether additional anomaly-detection features, such as Isolation Forest scores, could improve investigation prioritization.
3. Apply the previous mthodologies to real world datasets.


# Reproducibility

## Installation

This project uses Python ≥3.10 and [uv](https://docs.astral.sh/uv/) to manage its environment and dependencies.

### System Requirements

- ​**OS**: Linux/macOS/Windows (Tested on Ubuntu 22.04 LTS)
- ​**Python**: ~=3.13.0
- The experiment was run on a Github codespace with  2 CPU cores, 8 GB RAM, and 32 GB SSD storage

### Environment Setup

```bash
# Create virtual environment with uv (recommended)
uv venv
source .venv/bin/activate  # Unix/macOS
# .venv\Scripts\activate   # Windows
uv sync
```

Clone the repository:

```bash
git clone https://github.com/juananmonte/aml-working-paper.git
cd aml-working-paper
```

Install the dependencies using the committed lockfile:

```bash
uv sync --locked
```

## Reproducing the experiments

On `configs/experiment.toml` set the desired parameters to evaluate. 

Open a new terminal and run:

```bash
uv run --locked python -m aml_working_paper.run --config configs/experiment.toml --output-dir reports/runs/experiment-01
```

The configuration file controls the simulation, Bayesian sampling, window selection, and evaluation settings.

The output directory can be named freely. Its name does not set the experiment seed: the seed is specified in the configuration file.
Use a separate output directory for each experiment to keep results organized.

The `--locked` option requires the dependency lockfile to remain consistent with the project configuration.

# Jupyter Notebooks Alternative

In case there are issues with the previous commands, I have created Jupyter Notebooks to run the entirity of the prjects in a more interactive manner. The order is:

1. DGP_interactive
2. Preprocess_interactive
3. Model_interactive
4. Routing_interactive
5. Causal_interactive

- These notebooks replicate everything in run.py and have the same guidelines as the .py files. 


## License

This project is licensed under the [MIT license License](LICENSE).

--------

## Citation

If you use this work, please cite:

```bibtex
@article{author2026project,
  title={Bayesian Uncertainty for Routing Local Causal Investigations},
  author={Juan Montenegro},
  journal={},
  volume={},
  pages={},
  year={2026},
  doi={}
}
```

# Acknowledgements

The repository was made using [Cookiecutter Scientific Research](https://github.com/Vncntvx/cookiecutter-scientific-research), which provided the initial project structure and development tooling.
