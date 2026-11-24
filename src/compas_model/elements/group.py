from compas.datastructures import Mesh

from .element import Element


class Group(Element):
    """Class representing a group of elements.

    Note that this class does not implement any specific attributes or methods for grouping.
    It only serves as a syntactically cleaner way to represent a collection of elements.

    A group has no geometry of its own: its geometry is an empty mesh and it is
    empty, so spatial searches (the model BVH, collisions, contacts) leave it out.

    """

    @property
    def is_empty(self) -> bool:
        return True

    def compute_base_geometry(self) -> Mesh:
        return Mesh()
