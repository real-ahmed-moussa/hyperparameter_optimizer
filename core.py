# Import Libraries
from sklearn.model_selection import KFold, cross_val_score
import inspect
import numpy as np
import time


""" [0] Helper Functions for Interpreting Bounds """
def _is_categorical(b):
    """A bound given as a list (or array) is a set of categorical options."""
    return isinstance(b, (list, np.ndarray))


def _is_float(b):
    """A numeric bound is a float range if either end is a float, otherwise an integer range."""
    return isinstance(b[0], float) or isinstance(b[1], float)


def _sample(b):
    """Draw a random value from a single bound."""
    if _is_categorical(b):
        return b[np.random.randint(len(b))]                                             # Index-based, so options may be tuples, None, etc.
    if _is_float(b):
        return float(np.random.uniform(b[0], b[1]))
    return int(np.random.randint(b[0], b[1] + 1))


def _obj_array(values):
    """Build a 1D object array without numpy merging tuple values into extra dimensions."""
    arr = np.empty(len(values), dtype=object)
    for i, v in enumerate(values):
        arr[i] = v
    return arr


""" [1] Define the Core Hyperparameter Optimization Class """
class HyperparameterOptimizer:

    # [1] Initialization Method
    def __init__(self, obj_func, params, scoring, opt_type="max", cv=5, verbose=1, n_jobs=-1):
        """
        Initialize the HyperparameterOptimizer class with configuration settings.

        Args:
            obj_func: What to optimize. One of:
                      (1) A Scikit-learn compatible model or pipeline (anything with get_params/set_params).
                      (2) A KerasModel or TorchModel wrapper (see below) for native TensorFlow/Keras or PyTorch models.
                      (3) A plain function f(params, features, target) -> score, where params is a dict of
                          hyperparameter values. The function does its own training/validation; `cv` and `scoring` are not used.
            params (dict): Dictionary whose keys are the hyperparameter names, in the same order as `bounds`.
            scoring (str or callable): Performance metric for evaluation. For Scikit-learn models, any Scikit-learn scoring.
                                       For KerasModel/TorchModel, one of the names in SUPPORTED_SCORING or a function
                                       f(y_true, y_pred) -> float.
            opt_type (str): Optimization mode - "max" for maximization or "min" for minimization.
            cv (int): Number of cross-validation folds.
            verbose (int): Flag for verbosity (1 to enable logging).
            n_jobs (int): Number of parallel jobs for Scikit-learn cross-validation (-1 uses all cores).
                          KerasModel/TorchModel folds always run one at a time.
        """

        if opt_type not in ("max", "min"):
            raise ValueError("opt_type must be 'max' or 'min', got {!r}.".format(opt_type))
        self._backend = _detect_backend(obj_func)

        self.obj_func = obj_func
        self.params = params
        self.scoring = scoring
        self.opt_type = opt_type
        self.cv = cv
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.best_params = None


    # Helper: Is `new` a Better Score than `old`?
    def _better(self, new, old):
        return new > old if self.opt_type == "max" else new < old


    # Helper: Validate Bounds against the Parameters and the Model
    def _check_inputs(self, bounds):
        if len(bounds) != len(self.params):
            raise ValueError("Got {} bounds for {} parameters; they must match one-to-one and in order."
                             .format(len(bounds), len(self.params)))
        if self._backend == "sklearn":
            valid = self.obj_func.get_params()
        elif self._backend == "framework":
            valid = self.obj_func.param_names()                                         # None when build_fn accepts **kwargs
        else:
            valid = None                                                                # Plain function: names are its own business
        if valid is not None:
            unknown = [k for k in self.params if k not in valid]
            if unknown:
                raise ValueError("These parameters are not valid for the model: {}.".format(unknown))


    # Helper: Record the Best Parameters Found (and set them onto a Scikit-learn model)
    def _apply_params(self, dec_vars):
        self.best_params = dict(zip(self.params, dec_vars))
        if self._backend == "sklearn":
            self.obj_func.set_params(**self.best_params)


    # [2] Particle Swarm Optimization Method
    def optimizePSO(self, features, target, nParticles, bounds, w=0.5, c1=1, c2=1, maxIter=20, mutation_prob=0.1):
        """
        The function utilizes Particle Swarm (PSO) optimization for finding the optimal values of the machine learning (ML) algorithm/pipeline hyperparameters.

        Args:
            features: A dataset containing the input features for the ML algorithm/pipeline.
            target: The target variable of the ML algorithm/pipeline.
            nParticles (int): The number of particles in the swarm.
            bounds (list): The bounds of the hyperparameter values [(x1_min, x1_max), (x2_min, x2_max), [cat_1, cat_2, ...], ... ].
                           Tuples of floats are continuous ranges, tuples of ints are integer ranges, and lists are categorical options.
                           The length should be equal to the number of hyperparameters.
            w (float): The inertia weight.
            c1 (float): The cognitive component weight.
            c2 (float): The social component weight.
            maxIter (int): The maximum number of optimization iterations.
            mutation_prob (float): The probability of mutation for categorical parameters.

        Outputs:
            particles (list): The particles used in the algorithm including their positions and values.
            best_history (list): Values of optimal solutions in all the iterations.
            best_pos (ndarray): The position of the optimal solution.
            best_score (float): The score of the optimal solution.

        After the run, the model (`obj_func`) holds the best parameters found (it is not refit).
        """

        # 1. Start Optimization Time Recording
        print("PSO hyperparameter optimization has started . . .")
        start_time = time.time()

        # Keep each bound as its own object (np.array would merge equal-length bounds into a 2D array)
        bounds = list(bounds)
        self._check_inputs(bounds)


        # 2. Initialize Gbest Position and Score
        print("Initializing Global Best Position and Score . . .")
        Gbest_pos = None                                                                # Temporary Position of the Global Best Solution
        Gbest_score = -np.inf if self.opt_type == "max" else np.inf


        # 3. Initialize Particles
        print("Initializing Swarm Particles . . .")
        particles = []
        for _ in range(nParticles):
            position = _obj_array([_sample(b) for b in bounds])

            # Velocities are continuous for all numeric parameters (integer positions are rounded instead)
            velocity = _obj_array([
                                    0.0 if _is_categorical(b) else
                                    float(np.random.uniform(-abs(b[1] - b[0]), abs(b[1] - b[0])))
                                    for b in bounds
                                ])

            score = self.eval_objfunc(position, features, target)
            particle = {
                'position': position,
                'velocity': velocity,
                'best_position': position.copy(),
                'best_score': score
            }
            particles.append(particle)
            # Update Gbest Position and Score
            if self._better(score, Gbest_score):
                Gbest_pos = position.copy()
                Gbest_score = score


        # 4. Record Iterations' Optimal Gbest Values and Set Variable Values
        Gbest_history = []                                                              # Keep Track of Objective Function Value of Each Iteration

        # 4.1. Initialize Iterator
        iterator = 0


        # 5. Optimization Main Loop
        print("Starting Optimization Main Loop . . .")
        while iterator < maxIter:

            # 5.1. Setting the Actual Number of Iterations Variable
            iterator += 1

            # 5.2. Update Particle Values
            for particle in particles:

                # 5.2.1. Initialize New Velocity and Position
                new_velocity = np.zeros(len(bounds), dtype=object)
                new_position = np.zeros(len(bounds), dtype=object)

                # 5.2.2. Update Velocity and Position
                for i, b in enumerate(bounds):

                    if _is_categorical(b):                                              # Categorical Parameter
                        new_velocity[i] = 0.0                                           # No Velocity for Categorical Values
                        if np.random.rand() < mutation_prob:                            # Apply Mutation with Probability
                            new_position[i] = _sample(b)
                        else:
                            new_position[i] = particle['position'][i]                   # Keep the Current Value

                    else:                                                               # Numeric Parameter
                        # Calculate Cognitive and Social Components
                        r1, r2 = np.random.rand(2)
                        cognitive = c1 * r1 * (particle['best_position'][i] - particle['position'][i])
                        social = c2 * r2 * (Gbest_pos[i] - particle['position'][i])

                        # Update Velocity and Clip it to the Parameter Range
                        span = abs(b[1] - b[0])
                        new_velocity[i] = float(np.clip(w * particle['velocity'][i] + cognitive + social, -span, span))

                        # Update Position and Clip it to Bounds (rounding integer parameters)
                        pos = float(np.clip(particle['position'][i] + new_velocity[i], b[0], b[1]))
                        new_position[i] = pos if _is_float(b) else int(round(pos))

                # Fully Update Particle's Velocity and Position
                particle['velocity'] = new_velocity
                particle['position'] = new_position


                # 5.2.3. Evaluate New Position
                score = self.eval_objfunc(particle['position'], features, target)

                # 5.2.4. Update Pbest
                if self._better(score, particle['best_score']):
                    particle['best_score'] = score
                    particle['best_position'] = particle['position'].copy()

                # 5.2.5. Update Gbest
                if self._better(score, Gbest_score):
                    Gbest_pos = particle['position'].copy()
                    Gbest_score = score

            # 5.3. Record Gbest Score
            Gbest_history.append(Gbest_score)

            # 5.4. Printing
            if self.verbose == 1:
                print("Iteration #{}".format(iterator))
                print("Corresponding Optimal Solution: {}".format(Gbest_pos))
                print("Corresponding Optimum: {}".format(Gbest_score))
                print("------")


        # 6. Storing Optimization Variables in a Dictionary
        self.PSO_attributes = {
                                    "Number of Iterations": iterator,
                                    "Number of Particles": nParticles,
                                    "Inertia Weight": w,
                                    "Cognitive Weight": c1,
                                    "Social Weight": c2
                                }
        self.PSO_attritbutes = self.PSO_attributes                                       # Old misspelled name, kept for backward compatibility


        # 7. Storing Optimization Results in Callable Variables
        self.PSO_Particles = particles
        self.PSO_iterOptSols = {
                                    "Iterations' Index": np.arange(1, iterator+1),
                                    "Iteration's Optimum Value": Gbest_history
                               }
        self.PSO_finalOptimalSol = {
                                        "Optimal Solution Variables' Values": Gbest_pos,
                                        "Optimal Solution Value": Gbest_score
                                    }

        # Leave the Model Holding the Best Parameters Found
        self._apply_params(Gbest_pos)

        # Print a Closure Message
        end_time = time.time()
        total_exec_time = end_time - start_time
        print("Optimization Finished Successfully!")
        print("Optimization Concluded in {} Seconds.".format(np.round(total_exec_time,3)))


        return particles, Gbest_history, Gbest_pos, Gbest_score


    # [3] Pattern Search Optimization
    def optimizePS(self, features, target, bounds, mesh_size_coeff, acc_coeff, contr_coeff, search_method='gps', min_mesh_ratio=0.001, maxIter=20):
        """
        The function utilizes Pattern Search (PS) optimization for finding the optimal values of the machine learning (ML) algorithm/pipeline hyperparameters.

        Args:
            features: A dataset containing the input features for the ML algorithm/pipeline.
            target: The target variable of the ML algorithm/pipeline.
            bounds (list): The bounds of the hyperparameter values [(x1_min, x1_max), (x2_min, x2_max), [cat_1, cat_2, ...], ... ].
                           Tuples of floats are continuous ranges, tuples of ints are integer ranges, and lists are categorical options.
                           The length should be equal to the number of hyperparameters.
            mesh_size_coeff (float): The mesh size coefficient. For each dimension x_n, (1) when mesh_size_coeff >= 1: mesh_size_n = mesh_size_coeff * x_n_min
                                                                                        (2) when mesh_size_coeff < 1: mesh_size_n = mesh_size_coeff * x_n_max
                                     If this gives a mesh size of 0 (e.g. x_n_min = 0), 10% of the parameter range is used instead.
                                     The mesh size is capped to the parameter range, and is at least 1 for integer parameters.
            acc_coeff (float): The acceleration/mesh expansion coefficient.
            contr_coeff (float): The mesh contraction coefficient. Between [0, 1] and determines the percentage by which the mesh_size will be reduced if no better solutions are found.
            search_method (str): 'gps' for Generalized Pattern Search (in all directions).
                                 'mads' for Mesh Adaptive Direct Search (in positive and all-negative directions).
            min_mesh_ratio (float): Minimum mesh size as a percentage of parameter range.
            maxIter (int): The maximum number of iterations.

        Outputs:
            best_history (list): Values of optimal solutions in all the iterations.
            best_pos (ndarray): The position of the optimal solution.
            best_score (float): The score of the optimal solution.

        After the run, the model (`obj_func`) holds the best parameters found (it is not refit).
        """

        # 1. Start Optimization Time Recording
        print("Pattern Search hyperparameter optimization has started . . .")
        start_time = time.time()

        bounds = list(bounds)
        self._check_inputs(bounds)
        numeric_dims = [i for i, b in enumerate(bounds) if not _is_categorical(b)]


        # 2. Initialize the Algorithm
        print("Initializing Pattern Search . . .")

        # 2.1. Define Initial Mesh Size (unused for categorical parameters, which step one option at a time)
        mesh_size = np.ones(len(bounds), dtype=float)
        for i in numeric_dims:
            b = bounds[i]
            span = abs(b[1] - b[0])
            m = abs(mesh_size_coeff * b[0] if mesh_size_coeff >= 1 else mesh_size_coeff * b[1])
            if m == 0:
                m = 0.1 * span                                                          # Avoid a Zero Mesh that Would Never Move
            m = min(m, span)
            mesh_size[i] = m if _is_float(b) else max(1, int(round(m)))

        # 2.2. Initialize Base Point
        base_point_pos = _obj_array([_sample(b) for b in bounds])
        base_point_score = self.eval_objfunc(base_point_pos, features, target)

        # 2.3. Update Best Position and Score
        best_pos, best_score = base_point_pos.copy(), base_point_score

        # 2.4. Generate Search Directions (unit steps; categorical steps move to the next/previous option)
        n = len(bounds)
        def unit(dim, move):
            d = [0] * n
            d[dim] = move
            return tuple(d)

        if search_method == 'mads':
            # MADS: Positive Unit Directions plus One All-negative Direction over the Numeric Parameters
            directions = [unit(i, 1) for i in range(n)]
            if numeric_dims:
                directions.append(tuple(-1 if i in numeric_dims else 0 for i in range(n)))
        else:
            # GPS: Positive and Negative Unit Directions
            directions = [unit(i, m) for i in range(n) for m in (1, -1)]


        # 3. Record Iterations' Optimal Values and Set Variable Values
        best_history = []                                                               # Keep Track of Objective Function Value of Each Iteration

        # 3.1. Initialize Iterator
        iterator = 0


        # 4. Optimization Main Loop
        print("Starting Optimization Main Loop . . .")
        while iterator < maxIter:

            # 4.1. Setting the Actual Number of Iterations Variable
            iterator += 1
            improved = False

            # 4.2. Evaluate All Directions (opportunistic: the base point moves as soon as a better point is found)
            for direction in directions:
                trial = base_point_pos.copy()
                for dim, move in enumerate(direction):
                    if move == 0:
                        continue
                    b = bounds[dim]
                    if _is_categorical(b):                                              # Categorical
                        current_idx = list(b).index(trial[dim])
                        trial[dim] = b[(current_idx + move) % len(b)]
                    else:                                                               # Numerical
                        value = trial[dim] + mesh_size[dim] * move
                        # Enforce Bounds
                        if _is_float(b):
                            trial[dim] = float(np.clip(value, b[0], b[1]))
                        else:
                            trial[dim] = int(np.clip(round(value), b[0], b[1]))

                score = self.eval_objfunc(trial, features, target)

                # Check for Improvement
                if self._better(score, best_score):
                    best_score = score
                    best_pos = trial.copy()
                    base_point_pos = trial.copy()
                    improved = True

            # 4.3. Update Mesh Size (numeric parameters only)
            for i in numeric_dims:
                b = bounds[i]
                span = abs(b[1] - b[0])
                if improved:
                    mesh_size[i] = min(mesh_size[i] * acc_coeff, span)                  # Cap to Parameter Range
                elif _is_float(b):
                    mesh_size[i] = max(mesh_size[i] * contr_coeff, 1e-6 * span)
                else:
                    mesh_size[i] = max(1, int(round(mesh_size[i] * contr_coeff)))

            best_history.append(best_score)

            # 4.4. Printing
            if self.verbose == 1:
                print("Iteration #{}".format(iterator))
                print("Corresponding Optimal Solution: {}".format(best_pos))
                print("Corresponding Optimum: {}".format(best_score))
                print("------")

            # 4.5. Early Stopping
            if numeric_dims:
                should_stop = all(mesh_size[i] <= min_mesh_ratio * abs(bounds[i][1] - bounds[i][0]) for i in numeric_dims)
                reason = "Mesh size < {:.1f}% of parameter range.".format(min_mesh_ratio * 100)
            else:
                should_stop = not improved                                              # All-categorical: Stop at a Local Optimum
                reason = "No neighbouring categorical option improves the score."
            if should_stop:
                print("Stopping early: {}".format(reason))
                break


        # 5. Storing Optimization Variables in a Dictionary
        self.PS_attributes = {
                                "Mesh Size Coefficient": mesh_size_coeff,
                                "Acceleration Coefficient": acc_coeff,
                                "Contraction Coefficient": contr_coeff,
                                "Search Method": search_method
                            }
        self.PS_attritbutes = self.PS_attributes                                         # Old misspelled name, kept for backward compatibility


        # 6. Storing Optimization Results in Callable Variables
        self.PS_iterOptSols = {
                                "Iterations' Index": np.arange(1, iterator+1),
                                "Iteration's Optimum Value": best_history
                               }
        self.PS_finalOptimalSol = {
                                    "Optimal Solution Variables' Values": best_pos,
                                    "Optimal Solution Value": best_score
                                    }

        # Leave the Model Holding the Best Parameters Found
        self._apply_params(best_pos)


        # 7. Print a Closure Message
        end_time = time.time()
        total_exec_time = end_time - start_time
        print("Optimization Finished Successfully!")
        print("Optimization Concluded in {} Seconds.".format(np.round(total_exec_time,3)))

        return best_history, best_pos, best_score


    # [4] Objective Function Evaluation Function
    def eval_objfunc(self, dec_vars, features, target):
        """
        The function is used to evaluate the objective function value (mean cross-validation score) for a set of hyperparameter values.

        Inputs:
            dec_vars (ndarray): The hyperparameter values, in the same order as the keys of `params`.
            features: A matrix of features that are used as inputs for the objective function.
            target: A vector of target values that the objective function aims to predict.

        Outputs:
            cv_score (float): Mean cross-validation score for the given hyperparameter values.
        """

        # Match Keys and Values One-to-one, in Order
        values = dict(zip(self.params, dec_vars))

        # Plain Function: it Does its Own Training and Validation
        if self._backend == "callable":
            return float(self.obj_func(values, features, target))

        # Defining Cross-validation Object
        kf = KFold(n_splits=self.cv, shuffle=True, random_state=1)

        # Native Deep-learning Model: the Wrapper Runs the Folds Itself
        if self._backend == "framework":
            return self.obj_func.cv_score(values, features, target, kf, self.scoring)

        # Scikit-learn: Set the Decision Variables onto the Model
        self.obj_func.set_params(**values)

        # Evaluate Objective Function Value through Cross-validation [Time Consuming!]
        cv_score = cross_val_score(
                                    self.obj_func,
                                    features,
                                    target,
                                    cv=kf,
                                    scoring= self.scoring,
                                    error_score="raise",
                                    n_jobs=self.n_jobs
                                    ).mean()

        return cv_score


""" [2] Native Deep-learning Backends (TensorFlow/Keras and PyTorch) """

SUPPORTED_SCORING = ("accuracy", "balanced_accuracy", "f1", "f1_macro", "f1_weighted", "precision", "recall",
                     "roc_auc", "r2", "neg_mean_squared_error", "neg_root_mean_squared_error", "neg_mean_absolute_error")


def _scoring_table():
    """Scoring names supported by KerasModel/TorchModel -> (metric function, which predictions it needs)."""
    from sklearn import metrics as m
    return {
        "accuracy":                     (m.accuracy_score, "labels"),
        "balanced_accuracy":            (m.balanced_accuracy_score, "labels"),
        "f1":                           (m.f1_score, "labels"),
        "f1_macro":                     (lambda t, p: m.f1_score(t, p, average="macro"), "labels"),
        "f1_weighted":                  (lambda t, p: m.f1_score(t, p, average="weighted"), "labels"),
        "precision":                    (m.precision_score, "labels"),
        "recall":                       (m.recall_score, "labels"),
        "roc_auc":                      (None, "scores"),
        "r2":                           (m.r2_score, "values"),
        "neg_mean_squared_error":       (lambda t, p: -m.mean_squared_error(t, p), "values"),
        "neg_root_mean_squared_error":  (lambda t, p: -np.sqrt(m.mean_squared_error(t, p)), "values"),
        "neg_mean_absolute_error":      (lambda t, p: -m.mean_absolute_error(t, p), "values"),
    }


def _detect_backend(obj_func):
    """Work out how the optimizer should evaluate `obj_func`."""
    if isinstance(obj_func, _FrameworkModel):
        return "framework"
    if hasattr(obj_func, "get_params") and hasattr(obj_func, "set_params"):
        return "sklearn"
    root = type(obj_func).__module__.split(".")[0]
    if root in ("keras", "tensorflow", "tf_keras"):
        raise TypeError("Pass a function that builds the Keras model, wrapped in KerasModel(build_fn, ...), not a model instance.")
    if root == "torch":
        raise TypeError("Pass a function that builds the PyTorch module, wrapped in TorchModel(build_fn, ...), not a module instance.")
    if callable(obj_func):
        return "callable"
    raise TypeError("obj_func must be a Scikit-learn model, a KerasModel/TorchModel, or a function f(params, features, target).")


class _FrameworkModel:
    """Shared logic for KerasModel and TorchModel: parameter routing, cross-validation, and scoring."""

    # Hyperparameters Consumed by the Training Loop (everything else is passed to build_fn)
    TRAIN_PARAMS = ("epochs", "batch_size", "learning_rate", "optimizer")

    def __init__(self, build_fn, task, loss, optimizer, learning_rate, epochs, batch_size, from_logits):
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression', got {!r}.".format(task))
        self.build_fn = build_fn
        self.task = task
        self.loss = loss
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.from_logits = from_logits

    def param_names(self):
        """Names that can be tuned: build_fn's arguments plus the training parameters (None if build_fn takes **kwargs)."""
        sig = inspect.signature(self.build_fn).parameters.values()
        if any(p.kind == p.VAR_KEYWORD for p in sig):
            return None
        return {p.name for p in sig} | set(self.TRAIN_PARAMS)

    def _split_params(self, values):
        """Split tuned values into training settings and build_fn arguments."""
        train = {k: values.get(k, getattr(self, k)) for k in self.TRAIN_PARAMS}
        train["epochs"], train["batch_size"] = int(train["epochs"]), int(train["batch_size"])
        train["learning_rate"] = float(train["learning_rate"])
        model = {k: v for k, v in values.items() if k not in self.TRAIN_PARAMS}
        return train, model

    def cv_score(self, values, features, target, splitter, scoring):
        """Train a fresh model on each fold and return the mean validation score."""
        X = np.asarray(features, dtype=np.float32)
        y = np.asarray(target)
        if self.task == "classification":
            classes, y = np.unique(y, return_inverse=True)                              # Labels -> 0..k-1 (works for strings too)
            self._n_classes = len(classes)
        else:
            y = y.astype(np.float32)
            self._n_classes = None

        if callable(scoring):
            metric, needs = scoring, ("labels" if self.task == "classification" else "values")
        elif scoring in SUPPORTED_SCORING:
            metric, needs = _scoring_table()[scoring]
        else:
            raise ValueError("Unsupported scoring {!r} for KerasModel/TorchModel. Use one of {} or a function f(y_true, y_pred)."
                             .format(scoring, SUPPORTED_SCORING))

        train, model = self._split_params(values)
        scores = []
        for tr_idx, va_idx in splitter.split(X):
            raw = np.asarray(self._fit_predict(model, train, X[tr_idx], y[tr_idx], X[va_idx]))
            scores.append(self._score(metric, needs, y[va_idx], raw))
        return float(np.mean(scores))

    def _score(self, metric, needs, y_true, raw):
        """Turn raw network outputs into predictions and score them."""
        if self.task == "regression":
            pred = raw.reshape(-1) if raw.ndim > 1 and raw.shape[1] == 1 else raw
            return metric(y_true, pred)

        if raw.ndim == 1 or raw.shape[1] == 1:                                          # Binary: one output unit
            proba = raw.reshape(-1)
            if self.from_logits:
                proba = 1 / (1 + np.exp(-proba))
            labels = (proba >= 0.5).astype(int)
        else:                                                                           # Multi-class: one unit per class
            proba = raw
            if self.from_logits:
                e = np.exp(raw - raw.max(axis=1, keepdims=True))
                proba = e / e.sum(axis=1, keepdims=True)
            labels = proba.argmax(axis=1)

        if needs == "labels":
            return metric(y_true, labels)
        from sklearn.metrics import roc_auc_score                                       # roc_auc needs probabilities
        if proba.ndim == 2 and proba.shape[1] == 2:
            return roc_auc_score(y_true, proba[:, 1])
        if proba.ndim == 2:
            return roc_auc_score(y_true, proba, multi_class="ovr")
        return roc_auc_score(y_true, proba)

    def _fit_predict(self, model_params, train_params, X_train, y_train, X_val):
        raise NotImplementedError


class KerasModel(_FrameworkModel):
    """
    Wrap a TensorFlow/Keras model so the optimizer can tune it natively.

    Args:
        build_fn: A function that takes hyperparameters as keyword arguments and returns an (uncompiled) Keras model.
                  Any tuned parameter that is not a training parameter (see below) is passed to it.
        task (str): "classification" or "regression".
        loss: Keras loss. Defaults to binary_crossentropy (2 classes), sparse_categorical_crossentropy (3+ classes)
              or mse (regression).
        optimizer: Keras optimizer name (e.g. "adam") or class. Tunable as "optimizer".
        learning_rate (float): Tunable as "learning_rate".
        epochs (int): Tunable as "epochs".
        batch_size (int): Tunable as "batch_size".
        from_logits (bool): False if the output layer applies sigmoid/softmax (the Keras convention), True for raw logits.
        fit_kwargs (dict): Extra keyword arguments for model.fit (e.g. callbacks).

    For classification, use 1 output unit for 2 classes, or one unit per class otherwise. Labels can be any values;
    they are encoded to 0..k-1 internally.
    """

    def __init__(self, build_fn, task="classification", loss=None, optimizer="adam", learning_rate=1e-3,
                 epochs=10, batch_size=32, from_logits=False, fit_kwargs=None):
        super().__init__(build_fn, task, loss, optimizer, learning_rate, epochs, batch_size, from_logits)
        self.fit_kwargs = fit_kwargs or {}

    def _fit_predict(self, model_params, train_params, X_train, y_train, X_val):
        try:
            import keras
        except ImportError:
            from tensorflow import keras

        keras.backend.clear_session()                                                   # Free graphs from previous folds
        model = self.build_fn(**model_params)

        opt = train_params["optimizer"]
        if isinstance(opt, str):
            opt = type(keras.optimizers.get(opt))                                       # Name -> optimizer class
        if not isinstance(opt, type):
            raise TypeError("KerasModel optimizer must be a name or an optimizer class (a fresh one is made per fold).")

        loss = self.loss
        if loss is None:
            if self.task == "regression":
                loss = keras.losses.MeanSquaredError()
            elif self._n_classes == 2:
                loss = keras.losses.BinaryCrossentropy(from_logits=self.from_logits)
            else:
                loss = keras.losses.SparseCategoricalCrossentropy(from_logits=self.from_logits)

        model.compile(optimizer=opt(learning_rate=train_params["learning_rate"]), loss=loss)
        model.fit(X_train, y_train, epochs=train_params["epochs"], batch_size=train_params["batch_size"],
                  verbose=0, **self.fit_kwargs)
        return model.predict(X_val, batch_size=train_params["batch_size"], verbose=0)


class TorchModel(_FrameworkModel):
    """
    Wrap a PyTorch model so the optimizer can tune it natively.

    Args:
        build_fn: A function that takes hyperparameters as keyword arguments and returns a torch.nn.Module.
                  Any tuned parameter that is not a training parameter (see below) is passed to it.
        task (str): "classification" or "regression".
        loss: A loss instance or class (e.g. nn.CrossEntropyLoss). Defaults to BCEWithLogitsLoss (2 classes),
              CrossEntropyLoss (3+ classes) or MSELoss (regression).
        optimizer: Optimizer name ("adam", "adamw", "sgd", "rmsprop", "adagrad") or a torch.optim class. Tunable as "optimizer".
        learning_rate (float): Tunable as "learning_rate".
        epochs (int): Tunable as "epochs".
        batch_size (int): Tunable as "batch_size".
        from_logits (bool): True if the module outputs raw logits (the PyTorch convention), False for probabilities.
        device (str): e.g. "cpu", "cuda", "mps". Defaults to "cuda" when available, otherwise "cpu".

    For classification, use 1 output unit for 2 classes, or one unit per class otherwise. Labels can be any values;
    they are encoded to 0..k-1 internally.
    """

    _OPTIMIZERS = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD", "rmsprop": "RMSprop", "adagrad": "Adagrad"}

    def __init__(self, build_fn, task="classification", loss=None, optimizer="adam", learning_rate=1e-3,
                 epochs=10, batch_size=32, from_logits=True, device=None):
        super().__init__(build_fn, task, loss, optimizer, learning_rate, epochs, batch_size, from_logits)
        self.device = device

    def _fit_predict(self, model_params, train_params, X_train, y_train, X_val):
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = self.build_fn(**model_params).to(device)

        opt = train_params["optimizer"]
        if isinstance(opt, str):
            if opt.lower() not in self._OPTIMIZERS:
                raise ValueError("Unknown optimizer {!r}; use one of {} or a torch.optim class.".format(opt, list(self._OPTIMIZERS)))
            opt = getattr(torch.optim, self._OPTIMIZERS[opt.lower()])
        opt = opt(model.parameters(), lr=train_params["learning_rate"])

        loss_fn = self.loss
        if loss_fn is None:
            if self.task == "regression":
                loss_fn = nn.MSELoss()
            else:
                loss_fn = nn.BCEWithLogitsLoss() if self._n_classes == 2 else nn.CrossEntropyLoss()
        elif isinstance(loss_fn, type):
            loss_fn = loss_fn()
        class_targets = isinstance(loss_fn, (nn.CrossEntropyLoss, nn.NLLLoss))         # These need integer class labels

        Xt = torch.as_tensor(X_train)
        yt = torch.as_tensor(y_train).long() if class_targets else torch.as_tensor(y_train).float()
        loader = DataLoader(TensorDataset(Xt, yt), batch_size=train_params["batch_size"], shuffle=True)

        model.train()
        for _ in range(train_params["epochs"]):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                out = model(xb)
                if not class_targets and out.ndim == yb.ndim + 1 and out.shape[-1] == 1:
                    out = out.squeeze(-1)                                               # (n, 1) output vs (n,) target
                loss_fn(out, yb).backward()
                opt.step()

        model.eval()
        val_loader = DataLoader(TensorDataset(torch.as_tensor(X_val)), batch_size=train_params["batch_size"])
        with torch.no_grad():
            outputs = [model(xb.to(device)).cpu() for (xb,) in val_loader]
        return torch.cat(outputs).numpy()
