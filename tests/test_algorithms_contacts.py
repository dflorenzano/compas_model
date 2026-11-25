import pytest
import numpy as np
from compas.data import json_dumps
from compas.data import json_loads
from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Brep
from compas.geometry import Frame
from compas.geometry import Polygon
from compas.tolerance import TOL

from compas_model.algorithms import brep_brep_contacts
from compas_model.algorithms import mesh_mesh_contacts
from compas_model.algorithms.contacts import is_opposite_normal_normal
from compas_model.algorithms.contacts import is_opposite_vector_vector
from compas_model.algorithms.contacts import polygon_polygon_overlap
from compas_model.geometry import PlanarRegion
from compas_model.interactions import Contact


CONTACT_CASES = [
    ([1, 0, 0], 1),
    ([0, 1, 0], 1),
    ([0, 0, 1], 1),
    ([1, 0.5, 0], 0.5),
    ([1, 0, 0.5], 0.5),
    ([1, 0.5, 0.5], 0.25),
    ([0.5, 1, 0], 0.5),
    ([0, 1, 0.5], 0.5),
    ([0.5, 1, 0.5], 0.25),
    ([0.5, 0, 1], 0.5),
    ([0, 0.5, 1], 0.5),
    ([0.5, 0.5, 1], 0.25),
]


def test_opposite_vector_predicates_preserve_numpy_boolean_results():
    u = [np.float64(1), np.float64(0), np.float64(0)]
    v = [np.float64(-1), np.float64(0), np.float64(0)]

    vector_result = is_opposite_vector_vector(u, v)
    normal_result = is_opposite_normal_normal(u, v)

    assert type(vector_result) is np.bool_
    assert type(normal_result) is np.bool_
    assert vector_result
    assert normal_result


def test_polygon_overlap_accepts_numpy_point_and_normal_arrays():
    boundary = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    normal = np.array([0.0, 0.0, 1.0])

    regions = polygon_polygon_overlap(boundary, boundary, normal, tolerance=1e-6, minimum_area=0.0)

    assert len(regions) == 1
    assert TOL.is_close(regions[0].area, 1.0)


@pytest.mark.parametrize(("vector", "size"), CONTACT_CASES)
def test_mesh_mesh_contacts(vector, size):
    box1 = Box(1, 1, 1)
    box2 = Box(1, 1, 1)
    box2.translate(vector)

    box1_mesh = box1.to_polygonal_surface().to_mesh()
    box2_mesh = box2.to_polygonal_surface().to_mesh()
    contacts = mesh_mesh_contacts(box1_mesh, box2_mesh)

    assert len(contacts) == 1
    assert TOL.is_close(contacts[0].size, size)


@pytest.mark.parametrize(("vector", "size"), CONTACT_CASES)
def test_brep_brep_contacts(vector, size):
    pytest.importorskip("compas_occ")
    box1 = Box(1, 1, 1)
    box2 = Box(1, 1, 1)
    box2.translate(vector)

    contacts = brep_brep_contacts(box1.to_brep(), box2.to_brep())

    assert len(contacts) == 1
    assert TOL.is_close(contacts[0].size, size)


@pytest.mark.parametrize("representation", ["mesh", "brep"])
def test_contacts_exclude_edge_only_contact(representation):
    if representation == "brep":
        pytest.importorskip("compas_occ")

    box1 = Box(1, 1, 1)
    box2 = Box(1, 1, 1)
    box2.translate([1, 1, 0])

    if representation == "mesh":
        assert mesh_mesh_contacts(box1.to_polygonal_surface().to_mesh(), box2.to_polygonal_surface().to_mesh()) == []
    else:
        assert brep_brep_contacts(box1.to_brep(), box2.to_brep()) == []


def test_mesh_contacts_return_disconnected_regions_separately():
    u_points = [(0, 0, 0), (3, 0, 0), (3, 3, 0), (2, 3, 0), (2, 1, 0), (1, 1, 0), (1, 3, 0), (0, 3, 0)]
    bar_points = [(-1, 2, 0), (-1, 2.5, 0), (4, 2.5, 0), (4, 2, 0)]
    u_mesh = Mesh.from_vertices_and_faces(u_points, [list(range(len(u_points)))])
    bar_mesh = Mesh.from_vertices_and_faces(bar_points, [list(range(len(bar_points)))])

    contacts = mesh_mesh_contacts(u_mesh, bar_mesh, minimum_area=0.01)
    repeated = mesh_mesh_contacts(u_mesh, bar_mesh, minimum_area=0.01)

    assert len(contacts) == 2
    assert all(TOL.is_close(contact.size, 0.5) for contact in contacts)
    assert [contact.frame.point for contact in contacts] == [contact.frame.point for contact in repeated]
    assert {contact.frame.point.x for contact in contacts} == {0.5, 2.5}


def test_mesh_contacts_apply_coplanarity_tolerance():
    source = Mesh.from_vertices_and_faces([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [[0, 1, 2, 3]])
    target = Mesh.from_vertices_and_faces([(0, 0, 0.0005), (0, 1, 0.0005), (1, 1, 0.0005), (1, 0, 0.0005)], [[0, 1, 2, 3]])

    assert mesh_mesh_contacts(source, target, tolerance=0.0001) == []
    assert len(mesh_mesh_contacts(source, target, tolerance=0.001)) == 1


def test_mesh_contacts_skip_nonplanar_polygon_faces():
    points = [(0, 0, 0), (1, 0, 0), (1, 1, 0.1), (0, 1, 0)]
    source = Mesh.from_vertices_and_faces(points, [[0, 1, 2, 3]])
    target = Mesh.from_vertices_and_faces(points, [[3, 2, 1, 0]])

    assert mesh_mesh_contacts(source, target, tolerance=0.001) == []


def test_contact_region_is_authoritative_and_serializable():
    exterior = Polygon([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]])
    hole = Polygon([[1, 1, 0], [1, 3, 0], [3, 3, 0], [3, 1, 0]])
    contact = Contact(region=PlanarRegion(exterior, holes=[hole], frame=Frame.worldXY()))
    restored = json_loads(json_dumps(contact))

    assert isinstance(restored, Contact)
    assert isinstance(restored.geometry, PlanarRegion)
    assert restored.frame == restored.region.frame
    assert restored.frame == Frame.worldXY()
    assert len(restored.holes) == 1
    assert TOL.is_close(restored.size, 12.0)
    assert TOL.is_close(restored.mesh.area(), 12.0)


def test_contact_requires_a_planar_region_and_does_not_serialize_derived_mesh():
    polygon = Polygon([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])

    with pytest.raises(TypeError, match="PlanarRegion"):
        Contact(polygon)  # type: ignore[arg-type]

    region = PlanarRegion(polygon)
    contact = Contact(region)
    contact.mesh

    assert contact.frame is region.frame
    assert contact.frame.zaxis.dot(polygon.normal()) > 0
    assert contact.__data__ == {"name": contact.name, "region": contact.region}


def test_contact_brep_preserves_holes_and_net_area():
    pytest.importorskip("compas_occ")
    exterior = Polygon([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]])
    hole = Polygon([[1, 1, 0], [1, 3, 0], [3, 3, 0], [3, 1, 0]])
    contact = Contact(region=PlanarRegion(exterior, holes=[hole], frame=Frame.worldXY()))

    assert type(contact.brep) is Brep
    assert TOL.is_close(contact.brep.area, contact.size)


def test_contact_brep_reports_missing_optional_backend(monkeypatch):
    from compas_model.interactions import contact as contact_module

    region = PlanarRegion(Polygon([[0, 0, 0], [1, 0, 0], [1, 1, 0]]))
    contact = Contact(region)

    def fail_import(name):
        raise ImportError(name)

    monkeypatch.setattr(contact_module, "import_module", fail_import)

    with pytest.raises(ImportError, match="optional COMPAS OCC backend"):
        contact.brep


def test_brep_contacts_preserve_holes_and_net_area():
    pytest.importorskip("compas_occ")
    exterior = Polygon([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]])
    hole = Polygon([[1, 1, 0], [1, 3, 0], [3, 3, 0], [3, 1, 0]])
    source = Contact(region=PlanarRegion(exterior, holes=[hole], frame=Frame.worldXY())).brep
    target = Polygon([[0, 4, 0], [4, 4, 0], [4, 0, 0], [0, 0, 0]]).to_brep()

    contacts = brep_brep_contacts(source, target, minimum_area=0.01)

    assert len(contacts) == 1
    assert len(contacts[0].holes) == 1
    assert TOL.is_close(contacts[0].size, 12.0)
    assert TOL.is_close(contacts[0].mesh.area(), 12.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tolerance": -1}, "tolerance"),
        ({"minimum_area": -1}, "minimum area"),
    ],
)
def test_contacts_reject_invalid_options(kwargs, message):
    mesh = Box(1, 1, 1).to_polygonal_surface().to_mesh()
    with pytest.raises(ValueError, match=message):
        mesh_mesh_contacts(mesh, mesh, **kwargs)


def test_brep_contacts_with_a_round_hole_in_a_face():
    # Two planks end to end, each 2 x 1 x 0.2 with a round core of radius 0.06 along its length.
    # Expected (written before the first run): one contact, the end face less the core:
    # 1 * 0.2 - pi * 0.06^2 = 0.18869 (the core is sampled with 32 points: 0.18876).
    pytest.importorskip("compas_occ")
    from compas.geometry import Brep
    from compas.geometry import Cylinder
    from compas.geometry import Frame

    def plank(x):
        box = Brep.from_box(Box(2, 1, 0.2, frame=Frame([x, 0, 0])))
        core = Brep.from_cylinder(Cylinder(0.06, 2.2, frame=Frame([x, 0, 0], [0, 1, 0], [0, 0, 1])))
        return Brep.from_boolean_difference(box, core)

    contacts = brep_brep_contacts(plank(0), plank(2), minimum_area=1e-2)

    assert len(contacts) == 1
    assert contacts[0].size == pytest.approx(0.18869, abs=1e-3)
    assert len(contacts[0].region.holes) == 1


def test_brep_contacts_next_to_a_face_with_a_round_hole():
    # A box on the long side of a plank: one contact of 1 x 0.2 on the side face; the end faces of the plank
    # (each with a round hole) are not in the contact and must not stop the computation.
    pytest.importorskip("compas_occ")
    from compas.geometry import Brep
    from compas.geometry import Cylinder
    from compas.geometry import Frame

    box = Brep.from_box(Box(2, 1, 0.2))
    core = Brep.from_cylinder(Cylinder(0.06, 2.2, frame=Frame([0, 0, 0], [0, 1, 0], [0, 0, 1])))
    plank = Brep.from_boolean_difference(box, core)
    side = Brep.from_box(Box(1, 1, 0.2, frame=Frame([0, 1, 0])))

    contacts = brep_brep_contacts(plank, side, minimum_area=1e-2)

    assert len(contacts) == 1
    assert contacts[0].size == pytest.approx(0.2)


def test_brep_contacts_skip_curved_faces():
    # Two cylinders side by side on a common base plate: each touches the plate on its flat end (pi * 0.25 = 0.785398;
    # as a polygon of 32 sides 0.780361: corrected after the first run, the tolerance of 5e-3 was too small),
    # and the curved faces are candidates of each other but give no planar contact and no error.
    pytest.importorskip("compas_occ")
    from compas.geometry import Brep
    from compas.geometry import Cylinder
    from compas.geometry import Frame

    plate = Brep.from_box(Box(4, 2, 0.2, frame=Frame([0, 0, -0.1])))
    left = Brep.from_cylinder(Cylinder(0.5, 1.0, frame=Frame([-0.5, 0, 0.5])))
    right = Brep.from_cylinder(Cylinder(0.5, 1.0, frame=Frame([0.5, 0, 0.5])))

    assert brep_brep_contacts(left, right, minimum_area=1e-2) == []
    contacts = brep_brep_contacts(left, plate, minimum_area=1e-2)
    assert len(contacts) == 1
    assert contacts[0].size == pytest.approx(0.780361, abs=1e-5)  # the circle sampled with 32 points: 16 * 0.25 * sin(pi / 16)


@pytest.mark.parametrize("corner", [(0, 0), (1, 0), (1, 1), (0, 1)])
def test_polygon_overlap_of_a_small_square_flush_in_a_corner_of_a_large_square(corner):
    # A column 0.3 x 0.3 on a square slab 6.3 x 6.3, flush with two of its sides.
    # Expected (written before the first run): the overlap is the small square, 0.09, at each of the four corners.
    # The best-fit frame of a square lies along its diagonals, so the local coordinates carry rounding noise;
    # in floating precision the overlay returned two points for the corner (0, 1). The coordinates are computed
    # (6.3 - 0.15, not 6.15) because the failure depends on the last bit.
    low, high = -0.15, 6.3 - 0.15
    x, y = (high - 0.3 if corner[0] else low), (high - 0.3 if corner[1] else low)
    large = Polygon([[low, low, 0], [high, low, 0], [high, high, 0], [low, high, 0]])
    small = Polygon([[x, y, 0], [x, y + 0.3, 0], [x + 0.3, y + 0.3, 0], [x + 0.3, y, 0]])

    regions = polygon_polygon_overlap(large, small, [0, 0, 1], 1e-6, 1e-2)

    assert len(regions) == 1
    assert regions[0].area == pytest.approx(0.09, abs=1e-6)
