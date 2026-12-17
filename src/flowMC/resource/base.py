from abc import ABC, abstractmethod


class Resource(ABC):
    """Base class for resources. Resources are objects such as local sampler and neural
    networks.

    This is an abstract template that should not be directly used.
    """

    @abstractmethod
    def __init__(self):
        raise NotImplementedError
