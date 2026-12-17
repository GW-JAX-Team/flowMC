from abc import ABC, abstractmethod


class Resource(ABC):
    """Base class for resources. Resources are objects such as local sampler and neural
    networks.

    This is an abstract template that should not be directly used.
    """

    @abstractmethod
    def __init__(self):
        raise NotImplementedError

    @abstractmethod
    def print_parameters(self) -> None:
        """Print the tunable parameters of the resource to the debug log."""
        raise NotImplementedError
