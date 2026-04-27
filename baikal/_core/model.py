from collections import defaultdict
from typing import Union, List, Dict, Set, Iterable, Optional

from baikal._core.data_placeholder import is_data_placeholder_list, DataPlaceholder
from baikal._core.digraph import DiGraph
from baikal._core.step import Step, InputStep, Node
from baikal._core.typing import ArrayLike
from baikal._core.utils import listify, safezip2, SimpleCache, unlistify

# Just to avoid function signatures painful to the eye
DataPlaceHolders = Union[DataPlaceholder, List[DataPlaceholder]]
ArrayLikes = Union[ArrayLike, List[ArrayLike]]
DataDict = Dict[Union[DataPlaceholder, str], ArrayLike]


def try_and_raise_with_cause(action):
    """Decorator to raise exception with information about where in the model
    the error happened with the original cause.
    """

    def decorator(func):
        pass

    return decorator


class Model(Step):
    """A Model is a network (more precisely, a directed acyclic graph) of Steps,
    and it is defined from the input/output specification of the pipeline.
    Models have fit and predict routines that, together with graph-based engine,
    allow the automatic (feed-forward) computation of each of the pipeline steps
    when fed with data.

    Parameters
    ----------
    inputs
        Inputs to the model.

    outputs
        Outputs of the model.

    targets
        Targets of the model.

    name
        Name of the model (optional). If no name is passed, a name will be
        automatically generated.
    """

    def __init__(
        self,
        inputs: DataPlaceHolders,
        outputs: DataPlaceHolders,
        targets: Optional[DataPlaceHolders] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name=name)

        def check(this: DataPlaceHolders, what: str) -> List:
            this = listify(this)
            if not is_data_placeholder_list(this):
                raise ValueError("{} must be of type DataPlaceholder.".format(what))
            if len(set(this)) != len(this):
                raise ValueError("{} must be unique.".format(what))
            return this

        inputs = check(inputs, "inputs")
        outputs = check(outputs, "outputs")
        if targets is not None:
            targets = check(targets, "targets")
        else:
            targets = []

        self._n_outputs = len(outputs)
        self._internal_inputs = inputs
        self._internal_outputs = outputs
        self._internal_targets = targets
        self._build()

    def _build(self):
        # Model uses the DiGraph data structure to store and operate on its DataPlaceholder and Steps.
        self._graph = build_graph_from_outputs(self._internal_outputs)

        # Collect data placeholders
        self._data_placeholders = {}
        for node in self._graph:
            for output in node.outputs:
                self._data_placeholders[output.name] = output

        # Collect steps
        self._steps = {node.step.name: node.step for node in self._graph}

        self._all_nodes_sorted = (
            self._graph.topological_sort()
        )  # Fail early if graph is acyclic
        self._nodes_cache = SimpleCache()
        self._get_required_nodes(
            self._internal_inputs, self._internal_targets, self._internal_outputs
        )

    def _get_required_nodes(
        self,
        given_inputs: Iterable[DataPlaceholder],
        given_targets: Iterable[DataPlaceholder],
        desired_outputs: Iterable[DataPlaceholder],
        *,
        allow_unused_inputs=False,
        allow_unused_targets=False,
        follow_targets=True,
        ignore_trainable_false=True
    ) -> List[Node]:
        """Backtrack from the desired outputs until the given inputs and targets
        to get the required steps. That is, find the ancestors of the nodes that
        provide the desired outputs. Raise an error if there is an ancestor whose
        input/target is not in the given inputs/targets. We assume a DAG (guaranteed
        by the success of topological_sort) and unique given_inputs, given_targets
        and required_outputs (guaranteed by the callers of this function).

        inputs and targets are handled separately to allow ignoring the targets
        when getting the required steps at predict time.

        Unused inputs might be allowed. This is the case in predict.
        Unused targets might be allowed. This is the case in fit.
        """
        trainable_flags = tuple(node.trainable for node in self._graph)

        # We use as keys all the information that affects the
        # computation of the required steps
        cache_key = (
            tuple(sorted(given_inputs)),
            tuple(sorted(given_targets)),
            tuple(sorted(desired_outputs)),
            allow_unused_inputs,
            allow_unused_targets,
            follow_targets,
            ignore_trainable_false,
            trainable_flags,
        )

        if cache_key in self._nodes_cache:
            return self._nodes_cache[cache_key]

        given_inputs = set(given_inputs)
        given_targets = set(given_targets)
        desired_outputs = set(desired_outputs)
        given_inputs_found = set()  # type: Set[DataPlaceholder]
        given_targets_found = set()  # type: Set[DataPlaceholder]
        required_nodes = set()  # type: Set[Node]

        # Depth-first search
        # backtracking stops if any of the following happen:
        #   - found a given input or target
        #   - found a known required step
        #   - hit an InputStep
        def backtrack(output):
            nodes_required_by_output = set()

            if output in given_inputs:
                given_inputs_found.add(output)
                return nodes_required_by_output

            if output in given_targets:
                given_targets_found.add(output)
                return nodes_required_by_output

            parent_node = output.node
            if parent_node in required_nodes:
                return nodes_required_by_output

            nodes_required_by_output = {parent_node}
            for input in parent_node.inputs:
                nodes_required_by_output |= backtrack(input)

            if follow_targets and (parent_node.trainable or ignore_trainable_false):
                for target in parent_node.targets:
                    nodes_required_by_output |= backtrack(target)

            return nodes_required_by_output

        for output in desired_outputs:
            required_nodes |= backtrack(output)

        # Check for missing inputs/targets
        # InputSteps that were reached by backtracking are missing inputs/targets.
        # We *do not* compare given_inputs_found/given_targets_found with
        # self._internal_inputs/self._internal_targets because we allow giving
        # intermediate inputs directly.
        missing_inputs_or_targets = set()  # type: Set[DataPlaceholder]
        for node in required_nodes:
            if isinstance(node.step, InputStep):
                missing_inputs_or_targets |= set(node.outputs)

        if missing_inputs_or_targets:
            raise ValueError(
                "The following inputs or targets are required but were not given:\n"
                "{}".format(
                    ",".join([input.name for input in missing_inputs_or_targets])
                )
            )

        # Check for any unused inputs/targets
        unused_inputs = given_inputs - given_inputs_found
        if unused_inputs and not allow_unused_inputs:
            raise ValueError(
                "The following inputs were given but are not required:\n{}".format(
                    ",".join([input.name for input in unused_inputs])
                )
            )

        unused_targets = given_targets - given_targets_found
        if unused_targets and not allow_unused_targets:
            raise ValueError(
                "The following targets were given but are not required:\n{}".format(
                    ",".join([target.name for target in unused_targets])
                )
            )

        required_nodes_sorted = [
            node for node in self._all_nodes_sorted if node in required_nodes
        ]
        self._nodes_cache[cache_key] = required_nodes_sorted

        return required_nodes_sorted

    def _normalize_data(
        self,
        data: Union[ArrayLikes, DataDict],
        data_placeholders: List[DataPlaceholder],
    ) -> Dict[DataPlaceholder, ArrayLike]:
        pass

    def _normalize_dict(self, data: DataDict) -> Dict[DataPlaceholder, ArrayLike]:
        pass

    @staticmethod
    def _normalize_list(
        data: ArrayLikes, data_placeholders: List[DataPlaceholder]
    ) -> Dict[DataPlaceholder, ArrayLike]:
        pass

    def get_step(self, name: str) -> Step:
        """Get a step (graph node) in the model by name.

        Parameters
        ----------
        name
            Name of the step.

        Returns
        -------
        The step.
        """
        # Steps are assumed to have unique names (guaranteed by success of build_graph_from_outputs)
        if name in self._steps.keys():
            return self._steps[name]
        raise ValueError("{} was not found in the model.".format(name))

    def get_data_placeholder(self, name: str) -> DataPlaceholder:
        """Get a data placeholder (graph half-edge) in the model by name.

        Parameters
        ----------
        name
            Name of the data placeholder.

        Returns
        -------
        The data placeholder.
        """
        pass

    def fit(
        self,
        X: Union[ArrayLikes, DataDict],
        y: Optional[Union[ArrayLikes, DataDict]] = None,
        **fit_params
    ):
        """Trains the model on the given input and target data.

        The model will automatically propagate the data through the pipeline and
        fit any internal steps that require training.

        Parameters
        ----------
        X
            Input data (independent variables). It can be either of:

                - A single array-like object (in the case of a single input)
                - A list of array-like objects (in the case of multiple inputs)
                - A dictionary mapping DataPlaceholders (or their names) to
                  array-like objects. The keys must be among the inputs passed
                  at instantiation.
        y
            Target data (dependent variables) (optional). It can be either of:

                - None (in the case all steps are either non-trainable and/or
                  unsupervised learning steps)
                - A single array-like object (in the case of a single target)
                - A list of array-like objects(in the case of multiple targets)
                - A dictionary mapping target DataPlaceholders (or their names) to
                  array-like objects. The keys must be among the targets passed
                  at instantiation.

            Targets required by steps that were set as non-trainable might
            be omitted.

        fit_params
            Parameters passed to the fit method of each model step, where each
            parameter name has the form ``<step-name>__<parameter-name>``.

        Returns
        -------

        """
        pass

    def predict(
        self,
        X: Union[ArrayLikes, DataDict],
        output_names: Optional[Union[str, List[str]]] = None,
    ) -> ArrayLikes:
        """Predict by applying the model on the given input data.

        Parameters
        ----------
        X
            Input data. It follows the same format as in the ``fit`` method.

        output_names
            Names of required outputs (optional). You can specify any final or
            intermediate output by passing the name of its associated data
            placeholder. This is useful for debugging. If not specified, it will
            return the outputs specified at instantiation.

        Returns
        -------
        array-like or list of array-like
            The computed outputs.
        """
        pass

    @try_and_raise_with_cause(action="fit")
    def _fit_node(self, node, Xs, ys, **fit_params):
        pass

    @try_and_raise_with_cause(action="compute")
    def _compute_node(self, node, Xs, cache):
        # TODO: Raise warning if computed output is already in cache.
        # This happens when recomputing a step that had a subset of its outputs already passed in the inputs.
        # TODO: Some regressors have extra options in their predict method, and they return a tuple of arrays.
        # https://scikit-learn.org/stable/glossary.html#term-predict
        pass

    @try_and_raise_with_cause(action="fit_compute")
    def _fit_compute_node(self, node, Xs, ys, cache, **fit_params):
        # TODO: same as _compute_node TODO?
        pass

    @staticmethod
    def _update_cache(cache, output_data, node):
        pass

    def get_params(self, deep=True):
        """Get the parameters of the model.

        Parameters
        ----------
        deep
            Get the parameters of any nested models.

        Returns
        -------
        params
            Parameter names mapped to their values.
        """
        pass

    def set_params(self, **params):
        """Set the parameters of the model.

        Parameters
        ----------
        params
            Dictionary mapping parameter names to their values. Valid parameter
            of the form ``<step-name>__<parameter-name>``). Entire steps can
            be replaced with ``<step-name>`` keys.

            When replacing a step, the new step will adopt the input/output/targets
            connectivity of the replaced step, including its name, trainable
            flag and compute function. Note that if the compute function is a method
            the new step must implement it too.

            Valid parameter keys can be listed with get_params().

        Returns
        -------
        self
        """
        # ----- 1. Replace steps
        for key in list(params.keys()):
            if key in self._steps:
                self._replace_step(key, params.pop(key))

        # ----- 2. Replace each step params
        # Collect params by step
        step_params = defaultdict(dict)
        for key, value in params.items():
            step_name, _, param_name = key.partition("__")
            step_params[step_name][param_name] = value

        # Set params for each step
        for step_name, params in step_params.items():
            step = self.get_step(step_name)
            step.set_params(**params)

        return self

    def _replace_step(self, step_key, new_step):
        # Transfer connectivity configuration from old step
        # to new step and rebuild the model graph
        # TODO: Add check for isinstance(new_step, Step) to fail early before messing things up
        old_step = self._steps[step_key]

        new_step._name = old_step._name
        new_step._nodes = old_step._nodes
        for node in new_step._nodes:
            node.step = new_step

        # Rebuild model
        self._build()

    @property
    def graph(self):
        """Get the graph associated to the model."""
        pass

    def __repr__(self):
        def data_placeholders_repr_short(data_placeholders: List[DataPlaceholder]):
            pass

        class_name = type(self).__name__
        args = [
            "{}={}".format(group, data_placeholders_repr_short(data_placeholders))
            for group, data_placeholders in [
                ("inputs", self._internal_inputs),
                ("outputs", self._internal_outputs),
                ("targets", self._internal_targets),
            ]
        ]
        args += ["name='{}'".format(self.name)]
        repr_ = "{}({})".format(class_name, ", ".join(args))
        if len(repr_) > 88:
            align = ",\n    "
            repr_ = "{}(\n    {}\n)".format(class_name, align.join(args))
        return repr_


def build_graph_from_outputs(outputs: Iterable[DataPlaceholder]) -> DiGraph:
    """Builds a graph by backtracking from a sets of outputs.

    It does so by backtracking recursively in depth-first fashion, jumping
    from outputs to steps in tandem until hitting a step with no inputs (an
    InputStep).

    It builds the graph including the targets, i.e. the graph at fit time.

    Parameters
    ----------
    outputs
        Outputs (data placeholders) from where the backtrack to build the
        graph starts.

    Returns
    -------
    graph
        The built graph.
    """
    graph = DiGraph()

    # Add nodes (a node represents a step at a given port)
    def collect_nodes_from(output):
        parent_node = output.node

        if parent_node in graph:
            return

        graph.add_node(parent_node)
        for input in parent_node.inputs:
            collect_nodes_from(input)
        for target in parent_node.targets:
            collect_nodes_from(target)

    for output in outputs:
        collect_nodes_from(output)

    # Add edges (data)
    for node in graph:
        for input in node.inputs:
            graph.add_edge(input.node, node, input)
        for target in node.targets:
            graph.add_edge(target.node, node, target)

    # Check that there are no steps with the same name
    steps_seen = {}  # type: Dict[str, Step]
    duplicated_names = []
    for node in graph:
        step_name = node.step.name
        if step_name not in steps_seen:
            steps_seen[step_name] = node.step
        elif node.step is not steps_seen[step_name]:
            duplicated_names.append(step_name)

    if duplicated_names:
        raise RuntimeError(
            "A graph cannot contain steps with duplicated names. "
            "Found the following duplicates:\n"
            "{}".format(duplicated_names)
        )

    return graph
