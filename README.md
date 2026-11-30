# Hyperparameter Optimizer

<p align="center">
  <img src="imgs/Hyperparameter Optimizer (Python Package).png" alt="hpo" width="300">
</p>

A lightweight and flexible Python library for hyperparameter tuning using metaheuristic techniques. Currently, the library includes **Particle Swarm Optimization (PSO)**, **Pattern Search (PS)**, a **Genetic Algorithm (GA)**, and **NSGA-II** for multi-objective optimization.

Designed for Scikit-learn-compatible models, this package offers an easy-to-use interface for optimizing model performance in just a few lines.

![PyPI version](https://img.shields.io/pypi/v/hyperparameter-optimizer.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
[![Downloads](https://static.pepy.tech/personalized-badge/hyperparameter-optimizer?period=total&units=international_system&left_color=grey&right_color=blue&left_text=Downloads)](https://pepy.tech/project/hyperparameter-optimizer)

---

## 📦 Installation

Install from PyPI:

```bash
pip install hyperparameter-optimizer
```

---

## ⚙️ Features

- ✅ Metaheuristic optimization using Particle Swarm Optimization (PSO), Pattern Search (PS), and a Genetic Algorithm (GA)
- ✅ Multi-objective optimization with NSGA-II (e.g. precision vs recall, accuracy vs training time), returning the Pareto front
- ✅ Supports continuous, integer, and categorical hyperparameters
- ✅ Compatible with any Scikit-learn estimator
- ✅ Native TensorFlow/Keras and PyTorch support (`KerasModel`, `TorchModel`)
- ✅ Any custom objective function `f(params, features, target) -> score`
- ✅ Custom scoring metrics
- ✅ Cross-validation built-in
- ✅ Verbose logging and full traceability

---

## 📚 API Reference

### `HyperparameterOptimizer`

```python
HyperparameterOptimizer(
                            obj_func,                       # Scikit-learn model/pipeline, KerasModel, TorchModel, or a function f(params, features, target) -> score.
                            params,                         # dictionary whose keys are the hyperparameter names, in the same order as `bounds`.
                            scoring,                        # scoring metric (e.g., 'accuracy'), or a list of metrics for optimizeNSGA2 (e.g., ['precision', 'recall']).
                            opt_type="max",                 # "max" (default) or "min"; with a list of metrics, one value for all or a list with one per metric.
                            cv=5,                           # number of cross-validation folds
                            verbose=1,                      # binary with a value of 1 (default) to show iteration information.
                            n_jobs=-1                       # parallel jobs for Scikit-learn cross-validation (-1 = all cores).
)
```

After a run, `optimizer.best_params` holds the best hyperparameters as a dict, and a Scikit-learn `obj_func` is left set to them (not refit).

### `optimizePSO`

```python
optimizePSO(
            features,                       # training features.
            target,                         # training target.
            nParticles,                     # number of particles in the swarm.
            bounds,                         # list of (min, max) tuples or a categorical list of choices. 
                                            # if either min/max is non-integer, the algorithm shall consider them as floats (i.e., continuous).
            w=0.5,                          # inertia weight.
            c1=1,                           # cognitive weight.
            c2=1,                           # social weight.
            maxIter=20,                     # maximum number of iterations.
            mutation_prob=0.1               # mtation probability -- for discrete hyperparameters.
)
```

### `optimizePS`

```python
optimizePS(
            features,                       # training features.
            target,                         # training target.
            bounds,                         # list of (min, max) tuples or a categorical list of choices. 
                                            # if either min/max is non-integer, the algorithm shall consider them as floats (i.e., continuous).
            mesh_size_coeff=0.6,            # mesh size coefficient.
            acc_coeff=1,                    # acceleration/mesh expansion coefficient.
            contr_coeff=0.5,                # mesh contraction coefficient.
            search_method="gps",            # new points exploration method; either 'gps' or 'mads'.
            min_mesh_ratio=0.001,           # minimum mesh size as a percentage of parameter range.
            maxIter=25                      # maximum number of iterations.
)
```

### `optimizeGA`

```python
optimizeGA(
            features,                       # training features.
            target,                         # training target.
            popSize,                        # number of individuals in the population.
            bounds,                         # list of (min, max) tuples or a categorical list of choices.
                                            # if either min/max is non-integer, the algorithm shall consider them as floats (i.e., continuous).
            crossover_prob=0.8,             # probability that two parents are combined (blend crossover for numbers, uniform for categories).
            mutation_prob=0.1,              # probability that each gene of a child is mutated.
            mutation_scale=0.1,             # standard deviation of numeric mutations, as a fraction of the parameter range.
            elitism=1,                      # number of best individuals copied unchanged into the next generation.
            tournament_size=3,              # number of individuals competing in each parent selection.
            maxIter=20                      # maximum number of generations.
)
```

Identical individuals are evaluated only once, so repeated integer/categorical candidates cost nothing extra.

### `optimizeNSGA2`

```python
optimizeNSGA2(
            features,                       # training features.
            target,                         # training target.
            popSize,                        # number of individuals in the population (and maximum size of the returned front).
            bounds,                         # list of (min, max) tuples or a categorical list of choices.
            crossover_prob=0.9,             # probability that two parents are combined.
            mutation_prob=0.1,              # probability that each gene of a child is mutated.
            mutation_scale=0.1,             # standard deviation of numeric mutations, as a fraction of the parameter range.
            tournament_size=2,              # number of individuals competing in each parent selection (by Pareto rank, then crowding).
            maxIter=20                      # maximum number of generations.
)
# returns: pareto_front, population, history
```

Requires a list of metrics in `scoring`. Each entry of `pareto_front` is `{'params': {...}, 'scores': {...}}`, sorted best-first on the first objective; `optimizer.pareto_params` holds just the parameter dicts and `optimizer.NSGA2_allEvaluated` every unique solution evaluated. There is no single best solution, so the model is not modified: pick a point from the front and train with it.

---

## 🚀 Quickstart

Here's a basic example of how to use **Hyperparameter Optimizer** with a Scikit-learn model (e.g., `RandomForestClassifier`):

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from hyperparameter_optimizer import HyperparameterOptimizer

# Load data
X, y = load_iris(return_X_y=True)

# Define parameter space
param_space = {
    'n_estimators': [],
    'max_depth': [],
    'criterion': []
}

# Initialize the optimizer
optimizer = HyperparameterOptimizer(
                                        obj_func=RandomForestClassifier(),
                                        params=param_space,
                                        scoring='accuracy',
                                        opt_type='max',
                                        cv=3,
                                        verbose=1
                                    )

# Run optimization
# [1] Particle Swarm Optimization
particles, Gbest_history, Gbest_pos, Gbest_score = optimizer.optimizePSO(
                                                                            features = X,
                                                                            target = y,
                                                                            nParticles = 10,
                                                                            bounds = [(10, 1000), (1, 10), ['gini', 'entropy']],
                                                                            maxIter = 10
                                                                    )
print("Best Params:", Gbest_pos)
print("Best Score:", Gbest_score)

# [2] Pattern Search Optimization
Gbest_history2, Gbest_pos2, Gbest_score2 = optimizer.optimizePS(
                                                                    features = X,
                                                                    target = y,
                                                                    bounds = [(10, 1000), (1, 10), ['gini', 'entropy']],
                                                                    mesh_size_coeff = 0.1,
                                                                    acc_coeff = 1,
                                                                    contr_coeff = 0.50,
                                                                    maxIter = 10
                                                            )
print("Best Params:", Gbest_pos2)
print("Best Score:", Gbest_score2)

# [3] Genetic Algorithm Optimization
population, Gbest_history3, Gbest_pos3, Gbest_score3 = optimizer.optimizeGA(
                                                                    features = X,
                                                                    target = y,
                                                                    popSize = 10,
                                                                    bounds = [(10, 1000), (1, 10), ['gini', 'entropy']],
                                                                    maxIter = 10
                                                            )
print("Best Params:", Gbest_pos3)
print("Best Score:", Gbest_score3)

```

---

## 🔥 TensorFlow/Keras and PyTorch

Wrap a function that **builds** the network in `KerasModel` or `TorchModel`. The optimizer then cross-validates natively: on every fold it builds a fresh model with the candidate hyperparameters, trains it and scores it on the held-out data. TensorFlow and PyTorch are only imported when you use these wrappers.

- The names `epochs`, `batch_size`, `learning_rate` and `optimizer` tune the training loop; every other name is passed to your build function.
- `task` is `"classification"` (default) or `"regression"`. For classification, use 1 output unit for 2 classes or one unit per class otherwise; labels can be any values (strings too).
- The loss defaults to binary/categorical cross-entropy or MSE to match the task, or pass your own with `loss=`.
- Scoring: `accuracy`, `balanced_accuracy`, `f1`, `f1_macro`, `f1_weighted`, `precision`, `recall`, `roc_auc`, `r2`, `neg_mean_squared_error`, `neg_root_mean_squared_error`, `neg_mean_absolute_error`, or a function `f(y_true, y_pred)`.
- Folds run one at a time. Each candidate trains `cv` networks, so keep `epochs`, `cv`, `nParticles` and `maxIter` modest.

**Keras** (outputs are probabilities by default, i.e. a sigmoid/softmax output layer; set `from_logits=True` otherwise):

```python
import keras
from hyperparameter_optimizer import HyperparameterOptimizer
from hyperparameter_optimizer.core import KerasModel

def build(units, dropout):
    return keras.Sequential([
        keras.Input((X.shape[1],)),
        keras.layers.Dense(units, activation="relu"),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(1, activation="sigmoid"),
    ])

optimizer = HyperparameterOptimizer(
                                        obj_func=KerasModel(build, epochs=20),
                                        params={"units": [], "dropout": [], "learning_rate": [], "batch_size": []},
                                        scoring="accuracy",
                                        cv=3
                                    )
optimizer.optimizePSO(X, y, nParticles=5, maxIter=5,
                      bounds=[(8, 128), (0.0, 0.5), (1e-4, 1e-2), [16, 32, 64]])
print(optimizer.best_params)
```

**PyTorch** (outputs are logits by default, i.e. no final sigmoid/softmax; set `from_logits=False` otherwise; `device` defaults to CUDA when available):

```python
from torch import nn
from hyperparameter_optimizer import HyperparameterOptimizer
from hyperparameter_optimizer.core import TorchModel

def build(hidden, dropout):
    return nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 3))

optimizer = HyperparameterOptimizer(
                                        obj_func=TorchModel(build, epochs=30),
                                        params={"hidden": [], "dropout": [], "learning_rate": [], "optimizer": []},
                                        scoring="f1_macro",
                                        cv=3
                                    )
optimizer.optimizePS(X, y, bounds=[(8, 128), (0.0, 0.5), (1e-4, 1e-2), ["adam", "adamw", "sgd"]],
                     mesh_size_coeff=0.3, acc_coeff=2, contr_coeff=0.5, maxIter=10)
print(optimizer.best_params)
```

**Any other framework** – pass a plain function that trains and validates however you like and returns a score:

```python
from hyperparameter_optimizer import HyperparameterOptimizer

def objective(params, features, target):
    ...                                    # train with params["lr"], params["layers"], ...
    return validation_score

optimizer = HyperparameterOptimizer(objective, {"lr": [], "layers": []}, scoring=None)
optimizer.optimizePSO(X, y, nParticles=8, bounds=[(1e-4, 1e-1), (1, 4)])
```

---

## 🎯 Multi-objective Optimization (NSGA-II)

Pass several metrics in `scoring` and call `optimizeNSGA2`. One cross-validation run computes all of them, so extra objectives cost no extra training. The result is the **Pareto front**: the configurations where no metric can improve without another getting worse.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/pareto_front_dark.png">
    <img src="imgs/pareto_front_light.png" alt="NSGA-II Pareto front of precision vs. recall for a logistic regression tuned over C and its decision threshold" width="720">
  </picture>
</p>

- `opt_type` can be one value for all metrics or a list, e.g. `["max", "min"]`.
- `"fit_time"` is a special objective: the mean training time per fold in seconds (always minimized unless `opt_type` is a list).
- The precision/recall trade-off is driven mostly by the decision **threshold**, so tune it too: wrap a Scikit-learn classifier in `FixedThresholdClassifier` (Scikit-learn ≥ 1.5), or tune `"threshold"` directly on `KerasModel`/`TorchModel`.
- Works with every `obj_func` type; a plain function objective returns one value per metric.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from hyperparameter_optimizer import HyperparameterOptimizer

X, y = load_breast_cancer(return_X_y=True)
model = FixedThresholdClassifier(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))

optimizer = HyperparameterOptimizer(
                                        obj_func=model,
                                        params={"estimator__logisticregression__C": [], "threshold": []},
                                        scoring=["precision", "recall"],
                                        cv=3
                                    )
pareto_front, population, history = optimizer.optimizeNSGA2(X, y, popSize=16, maxIter=10,
                                                            bounds=[(0.001, 10.0), (0.05, 0.99)])

for point in pareto_front:
    print(point["scores"], point["params"])
```

Accuracy against training time works the same way: `scoring=["accuracy", "fit_time"]`.

---

## 🧠 How It Works

This library leverages four optimization techniques—**Particle Swarm Optimization (PSO), Pattern Search (PS), a Genetic Algorithm (GA), and NSGA-II**—to explore the hyperparameter space effectively.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/optimizer_comparison_dark.png">
    <img src="imgs/optimizer_comparison_light.png" alt="Best cross-validation accuracy found by PSO, Pattern Search and the Genetic Algorithm while tuning an SVM, over 120 evaluations" width="720">
  </picture>
</p>

    Particle Swarm Optimization simulates a group of particles (candidate solutions) moving through the search space. Each particle adjusts its position based on its own best-known position and the best-known position among its peers, enabling a balance between exploration and exploitation as the swarm converges toward an optimal solution.

    Pattern Search is a derivative-free method that explores the neighborhood of a current solution by systematically evaluating a set of search directions. If an improved solution is found, the algorithm moves in that direction and repeats the process, enabling efficient local refinement without relying on gradient information.

    A Genetic Algorithm evolves a population of candidate solutions over generations. The fittest candidates are chosen as parents by tournament selection, their hyperparameter values are combined through crossover and randomly perturbed through mutation, and the best candidates are carried over unchanged (elitism), so the population steadily moves toward better regions of the search space.

    NSGA-II (Non-dominated Sorting Genetic Algorithm II) extends the genetic algorithm to several objectives at once. Instead of a single score, candidates are ranked into Pareto fronts by non-dominated sorting, and ties within a front are broken by crowding distance, which favors candidates in sparsely covered regions. Parents and children compete together each generation (elitism), so the population converges to a well-spread approximation of the Pareto front.

Together, these methods provide robust global and local search capabilities for hyperparameter tuning.

---

## 🤝 Contributing

Pull requests are welcome.  
For major changes, please open an issue first to discuss what you would like to change.

---

## 📫 Contact

For feedback, bugs, or collaboration ideas:

- **GitHub**: [@real-ahmed-moussa](https://github.com/real-ahmed-moussa)  

---

## ⭐️ Show Your Support

If you find this project useful, consider giving it a ⭐️ on [GitHub](https://github.com/real-ahmed-moussa/hyperparameter-optimizer)!

---

## 📜 License

This project is licensed under the **MIT License**.  
© 2025 **Dr. Ahmed Moussa**
