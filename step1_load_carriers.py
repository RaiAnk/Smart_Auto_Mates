"""
STEP 1 : LOAD AND REDUCE  (STEP file -> parts -> carriers)

WHY     A mate is not between faces but between the surfaces under them.  So
        the first thing to do is throw the faces away and keep, per face, only
        the infinite analytic surface it lies on: its CARRIER.  Faces of one
        part on the same surface share one carrier, which is what makes a seat
        split into twenty faces one thing to mate against.
INPUT   a STEP file (part or assembly)
OUTPUT  ctx["parts"]            list of Part (placed in world coordinates)
        data/step1_parts.csv    one row per part: faces by kind, carriers
        data/step1_carriers.csv one row per carrier: kind, direction, position, radius, side, area
METHOD  OpenCascade reads the file and the assembly tree.  For each face the
        surface type and parameters come from the CAD kernel; the outward
        normal (which side the material is on) comes from the face orientation.
"""
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.Bnd import Bnd_Box
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as FaceMap
from OCP.collections import Sequence_TDF_Label as LabelSeq
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Pnt, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool

import guard

PLANE, CYL, CONE, SPHERE = "plane", "cylinder", "cone", "sphere"
KINDS = (PLANE, CYL, CONE, SPHERE)


def xyz(p):
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)


@dataclass
class Carrier:
    """An oriented analytic surface.
    plane    d = outward normal, e = offset (d.x = e on the surface), c = d*e
    cylinder d = axis direction (sign arbitrary), c = axis point nearest the origin, r = radius
    cone     d = axis direction from the apex into the cone, c = apex, ang = half angle
    sphere   c = centre, r = radius
    convex   True when the material is inside (a shaft, a ball); False for a hole"""
    kind: str
    d: np.ndarray
    c: np.ndarray
    e: float = 0.0
    r: float = 0.0
    ang: float = 0.0
    convex: bool = True
    faces: list = field(default_factory=list)
    lo: np.ndarray = None                      # bounding box of its faces, for the locality test in step 3
    hi: np.ndarray = None
    uid: int = -1                              # position in its part's carrier list

    def complement(self):
        """The surface that mates with this one: same place, material on the other side."""
        if self.kind == PLANE:
            return Carrier(PLANE, -self.d, self.c.copy(), -self.e, faces=list(self.faces))
        return Carrier(self.kind, self.d.copy(), self.c.copy(), 0.0, self.r, self.ang, not self.convex, list(self.faces))

    def moved(self, R, t):
        """The same surface after the rigid motion x -> R x + t."""
        d, c = R @ self.d, R @ self.c + t
        if self.kind == PLANE:
            e = float(d @ c)
            return Carrier(PLANE, d, d * e, e, faces=list(self.faces))
        return Carrier(self.kind, d, c, 0.0, self.r, self.ang, self.convex, list(self.faces))


@dataclass
class Part:
    index: int
    name: str
    path: str                                  # assembly path, unique per instance
    shape: object                              # the OpenCascade shape, already placed
    faces: list = field(default_factory=list)  # face id = position in this list
    face_kind: list = field(default_factory=list)
    face_carrier: list = field(default_factory=list)   # carrier index, or -1 for a freeform face
    face_box: dict = field(default_factory=dict)
    carriers: list = field(default_factory=list)
    bbox: np.ndarray = None
    mesh_lin: float = 0.05                     # chord tolerance the mesh was made with
    _meshed: bool = False
    _tris: dict = field(default_factory=dict)
    _outline: dict = field(default_factory=dict)
    _solid: tuple = None
    _arrays: dict = None

    def face_area(self, fid):
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(self.faces[fid], g)
        return g.Mass()

    def face_outline(self, fid, per_edge=9):
        """Points along the boundary of a face: its true extent in any direction."""
        if fid not in self._outline:
            pts = []
            ex = TopExp_Explorer(self.faces[fid], TopAbs_EDGE)
            while ex.More():
                try:
                    cur = BRepAdaptor_Curve(TopoDS.Edge(ex.Current()))
                    a, b = cur.FirstParameter(), cur.LastParameter()
                    if np.isfinite(a) and np.isfinite(b):
                        pts += [xyz(cur.Value(a + (b - a) * k / (per_edge - 1))) for k in range(per_edge)]
                except Exception:
                    pass                       # a degenerate edge has no curve
                ex.Next()
            self._outline[fid] = np.array(pts).reshape(-1, 3)
        return self._outline[fid]

    def mesh(self):
        """Triangulate once: 0.05 mm chords on small parts, up to 0.25 mm on large ones, one thread."""
        if not self._meshed:
            guard.check(f"meshing {self.name}")
            diag = float(np.linalg.norm(self.bbox[1] - self.bbox[0])) if self.bbox is not None else 0.0
            self.mesh_lin = float(min(0.25, max(0.05, diag / 3000.0)))
            BRepMesh_IncrementalMesh(self.shape, self.mesh_lin, False, 0.2, False)   # last False = single thread
            self._meshed = True

    def face_triangles(self, fid):
        """(n,3,3) triangles of a face, wound counter-clockwise seen from outside the material."""
        if fid not in self._tris:
            self.mesh()
            loc = TopLoc_Location()
            face = self.faces[fid]
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is None:
                self._tris[fid] = np.zeros((0, 3, 3))
            else:
                trsf = loc.Transformation()
                nodes = np.array([xyz(tri.Node(i).Transformed(trsf)) for i in range(1, tri.NbNodes() + 1)])
                idx = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
                if face.Orientation() == TopAbs_REVERSED:
                    idx = idx[:, ::-1]         # keep the winding pointing out of the material
                self._tris[fid] = nodes[idx]
        return self._tris[fid]

    def solid_mesh(self):
        """All triangles of the part, the face of each, and each triangle's box."""
        if self._solid is None:
            tris = [self.face_triangles(f) for f in range(len(self.faces))]
            owner = np.concatenate([np.full(len(t), f, dtype=np.int32) for f, t in enumerate(tris)])
            T = np.concatenate(tris)
            self._solid = (T, owner, T.min(1), T.max(1))
        return self._solid

    def arrays(self):
        """Carrier parameters as arrays grouped by kind, for the vectorised tests of step 3."""
        if self._arrays is None:
            self._arrays = {}
            for k in KINDS:
                cs = [c for c in self.carriers if c.kind == k]
                self._arrays[k] = dict(
                    ids=np.array([c.uid for c in cs], dtype=int),
                    d=np.array([c.d for c in cs]).reshape(-1, 3), c=np.array([c.c for c in cs]).reshape(-1, 3),
                    e=np.array([c.e for c in cs]), r=np.array([c.r for c in cs]), ang=np.array([c.ang for c in cs]),
                    convex=np.array([c.convex for c in cs], dtype=bool),
                    lo=np.array([c.lo for c in cs]).reshape(-1, 3), hi=np.array([c.hi for c in cs]).reshape(-1, 3))
        return self._arrays


def face_to_carrier(face):
    """The carrier of one face in world coordinates, or None for a freeform face."""
    surf = BRepAdaptor_Surface(face, True)
    kind = surf.GetType()
    if kind not in (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere):
        return None                                            # B-spline, torus, ...: not handled
    u = 0.5 * (surf.FirstUParameter() + surf.LastUParameter())
    v = 0.5 * (surf.FirstVParameter() + surf.LastVParameter())
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surf.D1(u, v, p, du, dv)
    n = np.cross(xyz(du), xyz(dv))                             # surface normal at a point of the face
    if np.linalg.norm(n) < 1e-12:
        return None
    n /= np.linalg.norm(n)
    if face.Orientation() == TopAbs_REVERSED:
        n = -n                                                 # now n points OUT of the material
    p = xyz(p)
    if kind == GeomAbs_Plane:
        e = float(n @ p)
        return Carrier(PLANE, n, n * e, e)
    if kind == GeomAbs_Cylinder:
        cyl = surf.Cylinder()
        a, o = xyz(cyl.Axis().Direction()), xyz(cyl.Location())
        a = a if next((x for x in a if abs(x) > 1e-9), 1) > 0 else -a     # one canonical sign for the axis
        o = o - a * (a @ o)                                    # the axis point nearest the origin
        radial = (p - o) - a * (a @ (p - o))
        return Carrier(CYL, a, o, 0.0, float(cyl.Radius()), 0.0, bool(n @ radial > 0))   # normal away from axis = shaft
    if kind == GeomAbs_Cone:
        cone = surf.Cone()
        a, apex = xyz(cone.Axis().Direction()), xyz(cone.Apex())
        if a @ (p - apex) < 0:
            a = -a                                             # axis points from the apex into the cone
        radial = (p - apex) - a * (a @ (p - apex))
        return Carrier(CONE, a, apex, 0.0, 0.0, abs(float(cone.SemiAngle())), bool(n @ radial > 0))
    sph = surf.Sphere()
    o = xyz(sph.Location())
    return Carrier(SPHERE, np.zeros(3), o, 0.0, float(sph.Radius()), 0.0, bool(n @ (p - o) > 0))


def build_part(index, name, path, shape):
    part = Part(index, name, path, shape)
    fmap = FaceMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    seen = {}                                                  # rounded carrier parameters -> carrier index
    for i in range(1, fmap.Extent() + 1):
        face, fid = TopoDS.Face(fmap.FindKey(i)), i - 1
        part.faces.append(face)
        car = face_to_carrier(face)
        box = Bnd_Box()
        BRepBndLib.Add_s(face, box)
        if not box.IsVoid():
            part.face_box[fid] = (xyz(box.CornerMin()), xyz(box.CornerMax()))
        if car is None:
            part.face_kind.append("freeform")
            part.face_carrier.append(-1)
            continue
        q = lambda v, s: tuple(np.round(np.asarray(v) / s).astype(np.int64).tolist())
        key = (car.kind, q(car.d, 1e-5), q(car.c, 1e-3), round(car.r / 1e-3), round(car.ang / 1e-5), car.convex)
        if key not in seen:                                    # first face on this surface
            seen[key] = len(part.carriers)
            car.uid = len(part.carriers)
            part.carriers.append(car)
        own = part.carriers[seen[key]]
        own.faces.append(fid)
        if fid in part.face_box:
            lo, hi = part.face_box[fid]
            own.lo = lo if own.lo is None else np.minimum(own.lo, lo)
            own.hi = hi if own.hi is None else np.maximum(own.hi, hi)
        part.face_kind.append(car.kind)
        part.face_carrier.append(seen[key])
    for c in part.carriers:                                    # a carrier with no box: never near anything
        if c.lo is None:
            c.lo, c.hi = np.full(3, np.inf), np.full(3, -np.inf)
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if not box.IsVoid():
        part.bbox = np.array([xyz(box.CornerMin()), xyz(box.CornerMax())])
    return part


def load_step(path):
    """Read a STEP file into a flat list of part instances, each placed in world coordinates."""
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)                                   # keep the part names
    if reader.ReadFile(path) != IFSelect_RetDone:
        raise IOError(f"cannot read STEP file: {path}")
    reader.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots = LabelSeq()
    tool.GetFreeShapes(roots)
    parts, seen = [], {}

    def name_of(label):
        attr = TDataStd_Name()
        return attr.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), attr) else "unnamed"

    def walk(label, loc, trail):                               # depth-first through the assembly tree
        name = name_of(label)
        if tool.IsAssembly_s(label):
            comps = LabelSeq()
            tool.GetComponents_s(label, comps)
            for i in range(1, comps.Length() + 1):
                ref = TDF_Label()
                if tool.GetReferredShape_s(comps.Value(i), ref):
                    walk(ref, loc.Multiplied(tool.GetLocation_s(comps.Value(i))), trail + [name])
            return
        full = "/".join(trail + [name])
        seen[full] = seen.get(full, 0) + 1
        if seen[full] > 1:
            full = f"{full}#{seen[full]}"                      # second instance of the same part
        part = build_part(len(parts), name, full, tool.GetShape_s(label).Moved(loc))
        if part.faces:
            parts.append(part)

    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i), TopLoc_Location(), [])
    return parts


def find_part(parts, ref):
    """A part by index, exact path, exact name, or unique fragment of its path."""
    if str(ref).isdigit():
        return parts[int(ref)]
    for test in (lambda p: p.path == ref, lambda p: p.name == ref, lambda p: ref.lower() in p.path.lower()):
        hit = [p for p in parts if test(p)]
        if len(hit) == 1:
            return hit[0]
        if len(hit) > 1:
            raise ValueError(f"'{ref}' matches several parts: {[p.path for p in hit][:6]}")
    raise ValueError(f"no part matches '{ref}'")


def run(ctx):
    guard.check("reading the STEP file")
    parts = load_step(ctx["step_file"])
    ctx["parts"] = parts

    rows_p, rows_c = [], []
    for p in parts:
        guard.check(f"tabulating {p.name}")
        kinds = pd.Series(p.face_kind).value_counts().to_dict()
        rows_p.append(dict(part=p.index, name=p.name, path=p.path, faces=len(p.faces), carriers=len(p.carriers),
                           **{k: kinds.get(k, 0) for k in (*KINDS, "freeform")}))
        for c in p.carriers:
            rows_c.append(dict(part=p.index, part_name=p.name, carrier=c.uid, kind=c.kind, convex=c.convex,
                               dx=c.d[0], dy=c.d[1], dz=c.d[2], cx=c.c[0], cy=c.c[1], cz=c.c[2],
                               offset=c.e, radius=c.r, half_angle_deg=np.degrees(c.ang), n_faces=len(c.faces),
                               area=sum(p.face_area(f) for f in c.faces)))
    pd.DataFrame(rows_p).to_csv(os.path.join(ctx["data"], "step1_parts.csv"), index=False)
    pd.DataFrame(rows_c).round(5).to_csv(os.path.join(ctx["data"], "step1_carriers.csv"), index=False)
    n_faces = sum(len(p.faces) for p in parts)
    n_car = sum(len(p.carriers) for p in parts)
    n_free = sum(k == "freeform" for p in parts for k in p.face_kind)
    ctx["funnel"].append(("faces in the assembly", n_faces))
    ctx["funnel"].append(("carriers (surfaces)", n_car))
    print(f"  {len(parts)} parts, {n_faces} faces -> {n_car} carriers ({n_free} freeform faces set aside)")
