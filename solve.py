import dolfinx
import dolfinx.mesh as mesh
import dolfinx.fem as fem
import dolfinx.fem.petsc as petsc
from petsc4py import PETSc
from mpi4py import MPI
import ufl
import basix.ufl
import ngsPETSc.utils.fenicsx as ngfx
import netgen.csg as csg
import numpy as np
import scipy.optimize as opt
import pandas as pd
from dolfinx.io import VTXWriter
from pathlib import Path



DEGREE = None
EXAMPLE = None
GAM0 = 0.0
N0 = 0.0
REF = False
A1 = None
MU = 1/3
DATAPATH = Path("")
VIEWPATH = Path("")
assert dolfinx.__version__ == "0.11.0.dev0"


def calc_hcurl_error(u, uh):
    if REF:
        domain_fine = u.function_space.mesh
        uh.x.scatter_forward()
        fine_mesh_cell_map = domain_fine.topology.index_map(domain_fine.topology.dim)
        num_cells_on_proc = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
        cells = np.arange(num_cells_on_proc, dtype=np.int32)
        interpolation_data = fem.create_interpolation_data(u.function_space, uh.function_space, cells)
        uh_interp = fem.Function(u.function_space)
        uh_interp.interpolate_nonmatching(uh, cells, interpolation_data)
        uh = uh_interp
    error_form = fem.form(ufl.inner(ufl.curl(u - uh), ufl.curl(u - uh))*ufl.dx + ufl.inner(u - uh, u - uh)*ufl.dx)
    error = np.sqrt(uh.function_space.mesh.comm.allreduce(fem.assemble_scalar(error_form), MPI.SUM))
    return error


def vtx_write(uh, filename, uex=None):
    CG1 = fem.functionspace(uh.function_space.mesh, ("P", 1, (3,)))
    ucg = fem.Function(CG1)
    if uex is not None:
        error_expr = fem.Expression(uh - uex, CG1.element.interpolation_points)
        ucg.interpolate(error_expr)
    else:
        ucg.interpolate(uh)
    with VTXWriter(
        uh.function_space.mesh.comm, filename, [ucg], engine="BP4"
        ) as vtx:
        vtx.write(0.0)


def create_initial_domain(num_initial_refine):

    if EXAMPLE == 1 or EXAMPLE == 3:
        cube1 = csg.OrthoBrick( csg.Pnt(-1,-1,0), csg.Pnt(0,0,1))
        cube2 = csg.OrthoBrick(csg.Pnt(0,-1,0), csg.Pnt(1,0,1))
        cube3 = csg.OrthoBrick(csg.Pnt(-1,0,0), csg.Pnt(0,1,1))
        geo = csg.CSGeometry()
        geo.Add(cube1 + cube2 + cube3)

    elif EXAMPLE == 2:
        cube = csg.OrthoBrick(csg.Pnt(-1,-1,-1), csg.Pnt(1,1,1))
        geo = csg.CSGeometry()
        geo.Add(cube)

    elif EXAMPLE == 4:
        cube = csg.OrthoBrick(csg.Pnt(-1,-1,-1), csg.Pnt(1,1,1))
        cyl = csg.Cylinder(csg.Pnt(0, 0, 0), csg.Pnt(0, 0, 1), 1)
        plx = csg.Plane(csg.Pnt(0, 0, 0), csg.Vec(-1, 0, 0))
        plx_ = csg.Plane(csg.Pnt(0, 0, 0), csg.Vec(1, 0, 0))
        ply = csg.Plane(csg.Pnt(0, 0, 0), csg.Vec(0, -1, 0))
        geo = csg.CSGeometry()
        geo.Add (cube*cyl*plx + cube*cyl*plx_*ply)

    geoModel = ngfx.GeometricModel(geo, MPI.COMM_WORLD)
    domain, (ct, ft), region_map = geoModel.model_to_mesh(gdim=3, hmax=2.0)
    for _ in range(num_initial_refine):
        domain = refine(domain, geoModel)
    return (domain, geoModel)


def exact_solution(domain):
    x, y, z = ufl.SpatialCoordinate(domain)
    zero = fem.Constant(domain, 0.0)

    if EXAMPLE == 1:
        uex = ufl.as_vector([ufl.pi*ufl.cos(ufl.pi*x)*ufl.sin(ufl.pi*y)*ufl.sin(ufl.pi*z),
                          ufl.pi*ufl.cos(ufl.pi*y)*ufl.sin(ufl.pi*z)*ufl.sin(ufl.pi*x),
                          ufl.pi*ufl.cos(ufl.pi*z)*ufl.sin(ufl.pi*y)*ufl.sin(ufl.pi*x)])
    
    elif EXAMPLE == 2:
        uex = ufl.as_vector([zero, zero*x, 
                             ufl.cos(.5*ufl.pi*x)*ufl.cos(.5*ufl.pi*y)*ufl.cos(.5*ufl.pi*z)])
    return uex


def data(domain):
    x, y, z = ufl.SpatialCoordinate(domain)

    if EXAMPLE == 1:
        alpha = lambda u: 1-.5/(1 + ufl.dot(ufl.curl(u), ufl.curl(u)))
        f = fem.Constant(domain, PETSc.ScalarType((0, 0, 0)))
        g = -3*ufl.pi**2*ufl.sin(ufl.pi*x)*ufl.sin(ufl.pi*y)*ufl.sin(ufl.pi*z)

    elif EXAMPLE == 2:
        def alpha(u):
            a0 = 1.0
            a1 = A1
            a2 = 1.0
            return a0 - a1*ufl.exp(-a2*ufl.dot(ufl.curl(u), ufl.curl(u)))
        uexpr = lambda x : (np.zeros(x.shape[1]), np.zeros(x.shape[1]), np.cos(.5*np.pi*x[0])*np.cos(.5*np.pi*x[1])*np.cos(.5*np.pi*x[2]))
        Vex = fem.functionspace(domain, (f"N{DEGREE}E", 3))
        u_interp = fem.Function(Vex)
        u_interp.interpolate(uexpr)
        f = ufl.curl(alpha(u_interp)*ufl.curl(u_interp))
        # f_ufl = ufl.curl(alpha(uex) * ufl.curl(uex))
        # Vcg = fem.functionspace(domain, ("P", DEGREE+1, (3,)))
        # f = fem.Function(Vcg)
        # f.interpolate(fem.Expression(f_ufl, Vcg.element.interpolation_points))
        g = -.5*ufl.pi*ufl.cos(.5*ufl.pi*x)*ufl.cos(.5*ufl.pi*y)*ufl.sin(.5*ufl.pi*z)

    elif EXAMPLE == 3:
        def alpha(u):
            ncurlu = ufl.dot(ufl.curl(u), ufl.curl(u))
            return 1 - ufl.conditional(ufl.gt(x, 0), 1, 0) / (4*(1+ncurlu)) - ufl.conditional(ufl.gt(y, 0), 1, 0) / (4*(1+ncurlu))
        r = 1/8
        f = ufl.as_vector([0, 0, 100*ufl.conditional(ufl.lt(abs(x), r),
                                                     ufl.conditional(ufl.lt(abs(y), r), 1, 0),
                                                     0)])
        g = fem.Constant(domain, 0.0)

    elif EXAMPLE == 4:
        def alpha(u):
            ncurlu = ufl.dot(ufl.curl(u), ufl.curl(u))
            return 1 - ufl.conditional(ufl.lt(x, 0), 1, 0) / (4*(1+ncurlu)) - ufl.conditional(ufl.gt(y, 0), 1, 0) / (4*(1+ncurlu))
        r = x**2 + y**2
        f = ufl.as_vector([0, 0, 100*ufl.conditional(ufl.lt(r, 1/4), 1, 0)])
        g = fem.Constant(domain, 0.0)
    return (alpha, f, g)


def set_gam_val(domain):
    N = domain.topology.index_map(domain.topology.dim).size_global
    return GAM0*(N/N0)**(-MU)


def set_LinearProblem(domain, g):
    S = fem.functionspace(domain, ("P", DEGREE))
    p, q = ufl.TrialFunction(S), ufl.TestFunction(S)
    apq = ufl.inner(ufl.grad(p), ufl.grad(q))*ufl.dx
    lq = -g*q*ufl.dx
    domain.topology.create_connectivity(domain.topology.dim-1, domain.topology.dim)
    boundary_facets = mesh.exterior_facet_indices(domain.topology)
    boundary_dofs_S = fem.locate_dofs_topological(S, domain.topology.dim-1, boundary_facets)
    bcs_S = [fem.dirichletbc(fem.Constant(domain, 0.0), boundary_dofs_S, S)]
    linear_problem_parameters={
        "ksp_type": "cg",
        "pc_type": "gamg",
        "ksp_rtol": 1e-8,
        "ksp_view": None,
        }
    LinearProblem = petsc.LinearProblem(
                a = apq,
                L = lq,
                bcs = bcs_S,
                petsc_options_prefix="linear_",
                petsc_options=linear_problem_parameters,
                )
    return LinearProblem


def set_NonlinearProblem(domain, ph, alpha, f, gam):
    V = fem.functionspace(domain, (f"N{DEGREE}E", 1))
    uh, v = fem.Function(V), ufl.TestFunction(V)
    F = (ufl.inner(alpha(uh)*ufl.curl(uh), ufl.curl(v)) + ufl.inner(gam*uh, v) - ufl.inner(f, v) - ufl.inner(gam*ufl.grad(ph), v))*ufl.dx
    domain.topology.create_connectivity(domain.topology.dim-1, domain.topology.dim)
    boundary_facets = mesh.exterior_facet_indices(domain.topology)
    boundary_dofs_V = fem.locate_dofs_topological(V, domain.topology.dim-1, boundary_facets)
    u_bc = fem.Function(V); u_bc.x.array[:] = 0.0
    bcs_V = [fem.dirichletbc(u_bc, boundary_dofs_V)]
    nonlinear_problem_parameters = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "basic",
        "ksp_type": "cg",
        "pc_type": "gamg",
        # "pc_type": "hypre",
        # "pc_hypre_type": "boomeramg",
        "snes_view": None,
        "snes_monitor": None,
        "ksp_monitor": None,
        }
    NonlinearProblem = petsc.NonlinearProblem(
                F,
                uh,
                bcs = bcs_V,
                petsc_options_prefix="nonlinear_",
                petsc_options=nonlinear_problem_parameters,
                )

    # construct hypre_ams preconditioner
    # snes = NonlinearProblem.solver
    # ksp = snes.getKSP()
    # pc = ksp.getPC()

    # S = fem.functionspace(domain, ("P", DEGREE))
    # p, q = ufl.TrialFunction(S), ufl.TestFunction(S)
    # boundary_dofs_S = fem.locate_dofs_topological(S, domain.topology.dim - 1, boundary_facets)
    # bcs_S = [fem.dirichletbc(fem.Constant(domain, 0.0), boundary_dofs_S, S)]

    # G = petsc.discrete_gradient(S, V)
    # G.assemble()
    # pc.setHYPREDiscreteGradient(G)

    # cvecs = []
    # for i in range(3):
    #     c = fem.Function(V)
    #     c.interpolate(lambda x: np.eye(3)[i][:, None] * np.ones((1, x.shape[1])))
    #     c.x.scatter_forward()
    #     cvecs.append(c.x.petsc_vec)
    # pc.setHYPRESetEdgeConstantVectors(*cvecs)

    # ag = fem.form(gam * ufl.inner(ufl.grad(p), ufl.grad(q)) * ufl.dx)
    # Ag = petsc.assemble_matrix(ag, bcs=bcs_S)
    # Ag.assemble()
    # pc.setHYPRESetBetaPoissonMatrix(Ag)
    # snes.setFromOptions()
    return NonlinearProblem
    

def estimate(domain, sol, dat, gam):
    (alpha, f, g) = dat
    (uh, ph) = sol
    DG0 = fem.functionspace(domain, ("DP", 0))
    w = ufl.TestFunction(DG0)
    n = ufl.FacetNormal(domain)
    h = ufl.CellDiameter(domain)
    h_avg = (h('+')+h('-'))/2

    eta1_sq = fem.Function(DG0)
    G1 = (
        ufl.inner(h**2 * (ufl.div(ufl.grad(ph)) - g)**2, w)*ufl.dx
        + ufl.inner(h_avg * ufl.jump(ufl.grad(ph), n)**2, w('+'))*ufl.dS
    )
    eta2_sq = fem.Function(DG0)
    G2 = (
        ufl.inner(h**2 * ufl.div((ufl.grad(ph) - uh))**2, w)*ufl.dx
        + ufl.inner(h_avg * ufl.jump((ufl.grad(ph) - uh), n)**2, w('+'))*ufl.dS
    )
    eta3_sq = fem.Function(DG0)
    RT3 = f - ufl.curl(alpha(uh) * ufl.curl(uh)) + gam * (ufl.grad(ph) - uh)
    v = ufl.cross(alpha(uh) * ufl.curl(uh), n)
    JF3 = v('+') + v('-')
    G3 = (
        ufl.inner(h**2 * ufl.inner(RT3, RT3), w)*ufl.dx
        + ufl.inner(h_avg * ufl.inner(JF3, JF3), w('+'))*ufl.dS
    )
    
    petsc.assemble_vector(eta1_sq.x.petsc_vec, fem.form(G1))
    petsc.assemble_vector(eta2_sq.x.petsc_vec, fem.form(G2))
    petsc.assemble_vector(eta3_sq.x.petsc_vec, fem.form(G3))
    eta1_sq.x.scatter_forward()
    eta2_sq.x.scatter_forward()
    eta3_sq.x.scatter_forward()
    eta1 = fem.Function(DG0)
    eta1.x.array[:] = np.sqrt(eta1_sq.x.array[:])
    eta2 = fem.Function(DG0)
    eta2.x.array[:] = np.sqrt(eta2_sq.x.array[:])
    eta3 = fem.Function(DG0)
    eta3.x.array[:] = np.sqrt(eta3_sq.x.array[:])
    return (eta1, eta2, eta3)


def mark(eta1, eta2, eta3, th12, th3):
    sq12 = eta1.x.array**2 + eta2.x.array**2
    sq3 = eta3.x.array**2
    
    def get_marked_cells(sq, theta):
        total_sq = np.sum(sq)
        if total_sq == 0: return np.array([], dtype=np.int32)
        
        idx = np.argsort(-sq)
        cum = np.cumsum(sq[idx])
        k = np.searchsorted(cum, (theta**2) * total_sq) + 1
        return idx[:min(k, len(sq))]

    cells12 = get_marked_cells(sq12, th12)
    cells3 = get_marked_cells(sq3, th3)

    return np.union1d(cells12, cells3).astype(np.int32)


def refine(domain, geoModel, cells_to_mark=False):
    if cells_to_mark is not False:
        geoModel.ngmesh.Elements2D().NumPy()['refine'] = 0
    else:
        DP0 = fem.functionspace(domain, ('DP', 0))
        markers = fem.Function(DP0)
        markers.x.array[:] = 1.0
        cells_to_mark = np.flatnonzero(np.isclose(markers.x.array.astype(np.int32), 1))

    domain, (ct, ft) = geoModel.refineMarkedElements(
        domain.topology.dim,
        cells_to_mark,
        netgen_flags={'refine_faces': True})
    return domain


def uniform_refinement(num_initial_refine, num_uniform_refine, uref=None):
    result = []
    if uref == None:
        sols = []
    (domain, geoModel) = create_initial_domain(num_initial_refine)
    for i in range(num_uniform_refine+1):
        alpha, f, g = data(domain)
        gam_val = set_gam_val(domain)#
        LinearProblem = set_LinearProblem(domain, g)
        ph = LinearProblem.solve()
        NonlinearProblem = set_NonlinearProblem(domain, ph, alpha, f, gam_val)
        uh = NonlinearProblem.solve()

        # data collection
        dofs = uh.function_space.dofmap.index_map.size_global
        nocs = domain.topology.index_map(domain.topology.dim).size_global
        niters = NonlinearProblem.solver.getLinearSolveIterations()
        (eta1, eta2, eta3) = estimate(domain, (uh, ph), (alpha, f, g), gam_val)
        estim_error = np.sqrt(eta1.x.petsc_vec.dot(eta1.x.petsc_vec) + eta2.x.petsc_vec.dot(eta2.x.petsc_vec) + eta3.x.petsc_vec.dot(eta3.x.petsc_vec))

        msg = f"Lv: {i} | Num of Cells: {nocs} | DoFs: {dofs} | Num of Iters: {niters}"
        data_row = {
            "Num of Cells": nocs,
            "DoFs": dofs,
            "Num of Iters": niters,
            "Estim Errors": estim_error,
        }
        if REF:
            if uref == None:
                sols.append(uh)
            else:
                hcurl_error = calc_hcurl_error(uref, uh)
                msg += f" | Ref Hcurl Error: {hcurl_error:.5f}"
                data_row["Hcurl Errors"] = hcurl_error
        else:
            uex = exact_solution(domain)
            hcurl_error = calc_hcurl_error(uex, uh)
            msg += f" | Hcurl Error: {hcurl_error:.5f}"
            data_row["Hcurl Errors"] = hcurl_error
        PETSc.Sys.Print(msg)
        result.append(data_row)
        df = pd.DataFrame(result)
        df.to_csv(DATAPATH / f"n{DEGREE}-uniform.csv", index=False)

        if i < num_uniform_refine:
            domain = refine(domain, geoModel)

    if REF == True and uref == None:
        uref = sols[-1]
        result.pop()
        for i in range(len(result)):
            hcurl_error = calc_hcurl_error(uref, sols[i])
            data_row = result[i]
            data_row["Hcurl Errors"] = hcurl_error
            df = pd.DataFrame(result)
            df.to_csv(DATAPATH / f"n{DEGREE}-uniform.csv", index=False)
        return uref
    else:
        return uh


def adaptive_refinement(num_initial_refine, num_adaptive_refine, th12, th3, uref=None):
    result = []
    if uref == None:
        sols = []
    (domain, geoModel) = create_initial_domain(num_initial_refine)
    for i in range(num_adaptive_refine + 1):
        (alpha, f, g) = data(domain)
        gam_val = set_gam_val(domain)
        LinearProblem = set_LinearProblem(domain, g)
        ph = LinearProblem.solve()
        NonlinearProblem = set_NonlinearProblem(domain, ph, alpha, f, gam_val)
        uh = NonlinearProblem.solve()

        (eta1, eta2, eta3) = estimate(domain, (uh, ph), (alpha, f, g), gam_val)
        estim_error = np.sqrt(eta1.x.petsc_vec.dot(eta1.x.petsc_vec) + eta2.x.petsc_vec.dot(eta2.x.petsc_vec) + eta3.x.petsc_vec.dot(eta3.x.petsc_vec))

        dofs = uh.function_space.dofmap.index_map.size_global
        nocs = domain.topology.index_map(domain.topology.dim).size_global
        niters = NonlinearProblem.solver.getLinearSolveIterations()
        msg = f"Lv: {i} | Num of Cells: {nocs} | DoFs: {dofs} | Num of Iters: {niters} | Estim Error: {estim_error: .5f}"
        data_row = {
            "Num of Cells": nocs,
            "DoFs": dofs,
            "Num of Iters": niters,
            "Estim Errors": estim_error,
        }

        if REF:
            if uref == None:
                sols.append(uh)
            else:
                hcurl_error = calc_hcurl_error(uref, uh)
                msg += f" | Ref Hcurl Error: {hcurl_error:.5f}"
                data_row["Hcurl Errors"] = hcurl_error
                vtx_write(uh, VIEWPATH / f"n{DEGREE}-adaptive/{i}.bp", None)
        else:
            uex = exact_solution(domain)
            hcurl_error = calc_hcurl_error(uex, uh)
            msg += f" | Hcurl Error: {hcurl_error:.5f}"
            data_row["Hcurl Errors"] = hcurl_error
            vtx_write(uh, VIEWPATH / f"n{DEGREE}-adaptive/{i}.bp", uex)

        PETSc.Sys.Print(msg)
        result.append(data_row)
        df = pd.DataFrame(result)
        df.to_csv(DATAPATH / f"n{DEGREE}-adaptive.csv", index=False)

        if i < num_adaptive_refine:
            cells_to_mark = mark(eta1, eta2, eta3, th12, th3)
            domain = refine(domain, geoModel, cells_to_mark)

    if REF == True and uref == None:
        uref = sols[-1]
        result.pop()
        for i in range(len(result)):
            hcurl_error = calc_hcurl_error(uref, sols[i])
            data_row = result[i]
            data_row["Hcurl Errors"] = hcurl_error
            df = pd.DataFrame(result)
            df.to_csv(DATAPATH / f"n{DEGREE}-adaptive.csv", index=False)
        return uref
    else:
        return uh


def test_gam_brute_force(num_initial_refine, gam_min, gam_max, num):
    domain, geoModel = create_initial_domain(num_initial_refine)
    alpha, f, g = data(domain)
    LinearProblem = set_LinearProblem(domain, g)
    ph = LinearProblem.solve()
    gam_vals = np.linspace(gam_min, gam_max, num)
    for gam_val in gam_vals:
        gam = fem.Constant(domain, gam_val)
        NonlinearProblem = set_NonlinearProblem(domain, ph, alpha, f, gam)
        uh = NonlinearProblem.solve()
        # (eta1, eta2, eta3) = estimate(domain, (uh, ph), (alpha, f, g), gam)
        # sq1 = np.sqrt(eta1.x.petsc_vec.dot(eta1.x.petsc_vec))
        # sq2 = np.sqrt(eta2.x.petsc_vec.dot(eta2.x.petsc_vec))
        # sq3 = np.sqrt(eta3.x.petsc_vec.dot(eta3.x.petsc_vec))
        # estim_error = np.sqrt(sq1**2 + sq2**2 + sq3**2)
        # msg = f"gam: {gam_val: .5f} | Estim Error: {estim_error: .5f} | eta1: {sq1: .5f} | eta2: {sq2: .5f} | eta3: {sq3: .5f}"
        if REF:
            pass
        else:
            uex = exact_solution(domain)
            J = ufl.inner(ufl.curl(uh - uex), ufl.curl(uh - uex))*ufl.dx + ufl.inner(uh - uex, uh - uex)*ufl.dx
            hcurl_error = np.sqrt(uh.function_space.mesh.comm.allreduce(fem.assemble_scalar(fem.form(J)), MPI.SUM))
            msg = f"gam: {gam_val: .5f} | Hcurl Error: {hcurl_error: .5f} "
        PETSc.Sys.Print(msg)
       

def find_optimal_gam(num_initial_refine, gam_min, gam_max, gam_tol):
    domain, geoModel = create_initial_domain(num_initial_refine)
    real_el = basix.ufl.real_element(domain.basix_cell())
    R = fem.functionspace(domain, real_el)
    gam = fem.Function(R)
    alpha, f, g = data(domain)

    LinearProblem = set_LinearProblem(domain, g)
    ph = LinearProblem.solve()
    uex = exact_solution(domain)

    def gradient(gam_val):
        gam.x.array[:] = gam_val
        NonlinearProblem = set_NonlinearProblem(domain, ph, alpha, f, gam)
        uh = NonlinearProblem.solve()

        V = uh.function_space
        v = ufl.TestFunction(V)
        F = (ufl.inner(alpha(uh)*ufl.curl(uh), ufl.curl(v)) + ufl.inner(gam*uh, v) - ufl.inner(f, v) - ufl.inner(gam*ufl.grad(ph), v))*ufl.dx
        boundary_facets = mesh.exterior_facet_indices(domain.topology)
        boundary_dofs_V = fem.locate_dofs_topological(V, domain.topology.dim-1, boundary_facets)
        u_bc = fem.Function(V); u_bc.x.array[:] = 0.0
        bcs_V = [fem.dirichletbc(u_bc, boundary_dofs_V)]

        J = ufl.inner(ufl.curl(uh - uex), ufl.curl(uh - uex))*ufl.dx + ufl.inner(uh - uex, uh - uex)*ufl.dx
        hcurl_error = np.sqrt(uh.function_space.mesh.comm.allreduce(fem.assemble_scalar(fem.form(J)), MPI.SUM))
        (eta1, eta2, eta3) = estimate(domain, (uh, ph), (alpha, f, g), gam)
        sq1 = np.sqrt(eta1.x.petsc_vec.dot(eta1.x.petsc_vec))
        sq2 = np.sqrt(eta2.x.petsc_vec.dot(eta2.x.petsc_vec))
        sq3 = np.sqrt(eta3.x.petsc_vec.dot(eta3.x.petsc_vec))
        estim_error = np.sqrt(sq1**2 + sq2**2 + sq3**2)
        PETSc.Sys.Print(f"gam: {gam_val: .5f} | Hcurl Error: {hcurl_error: .5f} | Estim Error: {estim_error: .5f} | eta1: {sq1: .5f} | eta2: {sq2: .5f} | eta3: {sq3: .5f}")
        
        dJdu = ufl.derivative(J, uh)
        dFdu = ufl.derivative(F, uh)
        dFdg = ufl.derivative(F, gam)
        lmbda = fem.Function(V)

        adjoint_parameters = {
            "ksp_type": "cg",
            "pc_type": "gamg",
        }

        problem = petsc.LinearProblem(
            ufl.adjoint(dFdu),
            -dJdu,
            bcs = bcs_V,
            petsc_options_prefix="adjoint",
            petsc_options=adjoint_parameters
        )

        lmbda = problem.solve()
        dLdg = ufl.action(ufl.adjoint(dFdg), lmbda)
        G = fem.assemble_scalar(fem.form(dLdg))
        return G

    result = opt.root_scalar(
        gradient,
        method='toms748', 
        bracket=[gam_min, gam_max],
        xtol=gam_tol,
    )
    gam.x.array[:] = result.root
    return gam


if __name__ == "__main__":
    # python solve.py --eg <1, 2a, 2b, 3> --deg <1, 2> --<uniform, adaptive> --<gamma>
    import argparse
    parser = argparse.ArgumentParser(prog='Adaptive mesh refinement for a quasilinear Maxwell system')
    parser.add_argument('--deg', type=int, help='Degree of system')
    parser.add_argument('--eg', type=str, help='Example index')
    parser.add_argument('--uniform', action="store_true", help='Uniform refinement')
    parser.add_argument('--adaptive', action="store_true", help='Adaptive refinement')
    parser.add_argument('--gamma', type=int, default=-1, help='Find optimal gamma, (default: -1)')
    args = parser.parse_args()
    DEGREE = args.deg
    eg = args.eg
    EXAMPLE = int(eg[0])
    if len(eg) > 1:
        A1 = dict({"a": 0.5, "b": 0.999})[eg[1]]

    if args.gamma >= 0:
        gam = find_optimal_gam(num_initial_refine=args.gamma, gam_min=0.05, gam_max=3, gam_tol=1e-5)
        PETSc.Sys.Print(f"Optimal gam: {gam.x.array[0]}")
        # test_gam_brute_force(num_uniform_refine=nu, gam_min=0.05, gam_max=3, num=10)

    uniform = args.uniform
    adaptive = args.adaptive

    if EXAMPLE == 1:
        DATAPATH = Path(f"data/example1/")
        DATAPATH.mkdir(parents=True, exist_ok=True)
        VIEWPATH = Path(f"view/example1/")
        VIEWPATH.mkdir(parents=True, exist_ok=True)
        ni = 1; N0 = 144; GAM0 = 1024 ; MU = 1/3
        if uniform:
            nu = {1: 5, 2: 4}[DEGREE]
            uniform_refinement(num_initial_refine=ni, num_uniform_refine=nu)
        if adaptive:
            na = 13; th = 0.5
            adaptive_refinement(num_initial_refine=ni, num_adaptive_refine=na, th12=th, th3=th)
    
    if EXAMPLE == 2:
        if A1 == 0.5:
            DATAPATH = Path(f"data/example2a/")
            DATAPATH.mkdir(parents=True, exist_ok=True)
            VIEWPATH = Path(f"view/example2a/")
            VIEWPATH.mkdir(parents=True, exist_ok=True)
        elif A1 == 0.999:
            DATAPATH = Path(f"data/example2b/")
            DATAPATH.mkdir(parents=True, exist_ok=True)
            VIEWPATH = Path(f"view/example2b/")
            VIEWPATH.mkdir(parents=True, exist_ok=True)
        if DEGREE == 1 and A1 == 0.5:
            ni = 2; N0 = 384; GAM0 = 1.0407; MU = 0.3604
            nu = 2; na = 15 ; th = 0.3
        elif DEGREE == 2 and A1 == 0.5:
            ni = 2; N0 = 384; GAM0 = 1.2349; MU = 0.3939
            nu = 2; na = 8 ; th = 0.3
        elif DEGREE == 1 and A1 == 0.999:
            ni = 2; N0 = 384; GAM0 = 1.1680; MU = 0.4697
            nu = 2; na = 15 ; th = 0.3
        elif DEGREE == 2 and A1 == 0.999:
            ni = 2; N0 = 384; GAM0 = 2.0238; MU = 0.5191
            nu = 2; na = 8  ; th = 0.3
        if uniform:
            uniform_refinement(num_initial_refine=ni, num_uniform_refine=nu)
        if adaptive:
            adaptive_refinement(num_initial_refine=ni, num_adaptive_refine=na, th12=th, th3=th)

    if EXAMPLE == 3:
        REF = True
        DATAPATH = Path(f"data/example3/")
        DATAPATH.mkdir(parents=True, exist_ok=True)
        VIEWPATH = Path(f"view/example3/")
        VIEWPATH.mkdir(parents=True, exist_ok=True)
        ni = 1; N0 = 144; GAM0 = 512 ; MU = 1/3
        nu = 4; na = 15; th = 0.3
        uref = uniform_refinement(num_initial_refine=ni, num_uniform_refine=nu)
        adaptive_refinement(num_initial_refine=ni, num_adaptive_refine=na, th12=th, th3=th, uref=uref)


    """ optimal gamma, Hcurl error for Example 2
        N1curl
            a1 = 0.5
                lv0: 1.0653,  1.19703
                lv1: 0.46946, 0.57895
                lv2: 0.23802, 0.29129
            a1 = 0.999
                lv0: 0.90446, 1.45590
                lv1: 0.28884, 0.80217
                lv2: 0.12824, 0.47650
        N2curl
            a1 = 0.5
                lv0: 0.82543, 0.94575
                lv1: 0.34352, 0.47744
                lv2: 0.16038, 0.24051
            a1 = 0.999
                lv0: 0.49736, 1.02932
                lv1: 0.16571, 0.60001
                lv2: 0.05742, 0.35485
    """