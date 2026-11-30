# Import Libraries
from sklearn.model_selection import KFold, cross_val_score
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
    def __init__(self, obj_func, params, scoring, opt_type="max", cv=5, verbose=1):
        """
        Initialize the HyperparameterOptimizer class with configuration settings.

        Args:
            obj_func: The machine learning model or pipeline to be optimized.
            params (dict): Dictionary whose keys are the hyperparameter names, in the same order as `bounds`.
            scoring (str): Performance metric for evaluation.
            opt_type (str): Optimization mode - "max" for maximization or "min" for minimization.
            cv (int): Number of cross-validation folds.
            verbose (int): Flag for verbosity (1 to enable logging).
        """

        if opt_type not in ("max", "min"):
            raise ValueError("opt_type must be 'max' or 'min', got {!r}.".format(opt_type))

        self.obj_func = obj_func
        self.params = params
        self.scoring = scoring
        self.opt_type = opt_type
        self.cv = cv
        self.verbose = verbose


    # Helper: Is `new` a Better Score than `old`?
    def _better(self, new, old):
        return new > old if self.opt_type == "max" else new < old


    # Helper: Validate Bounds against the Parameters and the Model
    def _check_inputs(self, bounds):
        if len(bounds) != len(self.params):
            raise ValueError("Got {} bounds for {} parameters; they must match one-to-one and in order."
                             .format(len(bounds), len(self.params)))
        valid = self.obj_func.get_params()
        unknown = [k for k in self.params if k not in valid]
        if unknown:
            raise ValueError("These parameters are not valid for the model: {}.".format(unknown))


    # Helper: Set the Best Parameters Found onto the Model
    def _apply_params(self, dec_vars):
        self.obj_func.set_params(**dict(zip(self.params, dec_vars)))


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

        # Defining Cross-validation Object
        kf = KFold(n_splits=self.cv, shuffle=True, random_state=1)

        # Set the Decision Variables onto the Model (keys and values are matched one-to-one, in order)
        self._apply_params(dec_vars)

        # Evaluate Objective Function Value through Cross-validation [Time Consuming!]
        cv_score = cross_val_score(
                                    self.obj_func,
                                    features,
                                    target,
                                    cv=kf,
                                    scoring= self.scoring,
                                    error_score="raise",
                                    n_jobs=-1
                                    ).mean()

        return cv_score
