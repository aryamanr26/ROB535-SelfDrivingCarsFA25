from sim import *
from utils import *

def nmpc_controller(kappa_table = None):
    T = 3 # TODO: planning horizon. keeping it very long helps in debugging but not necessary
    N = 30 # TODO: number of control intervals, initializing this incorrectly may cause matrix multiplicative errors
    h = T / N
    ###################### Modeling Start ######################
    # system dimensions
    Dim_state = 6
    Dim_ctrl  = 2
    Dim_aux   = 4 # (F_yf, F_yr, F_muf (slack front), F_mur (slack rear))

    xm = ca.MX.sym('xm', (Dim_state, 1))
    um = ca.MX.sym('um', (Dim_ctrl, 1))
    zm = ca.MX.sym('zm', (Dim_aux, 1))

    ## rename the control inputs
    Fx = um[0]
    delta = um[1]

    ## Air drag and Rolling Resistance
    Fd = param["Frr"] + param["Cd"] * xm[0]**2
    Fd = Fd * ca.tanh(- xm[0] * 100)
    Fb = 0.0
    ## 
    a = param["L_f"]
    b = param["L_r"]
    
    # hint: find useful functions in utils.py
    af, ar   = get_slip_angle(xm[0], xm[1], xm[2], delta, param=param)
    Fzf, Fzr = normal_load(Fx=Fx, param=param)
    Fxf, Fxr = chi_fr(Fx=Fx)

    Fyf = tire_model_ctrl(af, Fzf, Fxf, C_alpha=param["C_alpha_f"], mu=param['mu_f'])
    Fyr = tire_model_ctrl(ar, Fzr, Fxr, C_alpha=param["C_alpha_r"], mu=param['mu_r'])

    dUx  = (Fxf * ca.cos(delta) - zm[0] * ca.sin(delta) + Fxr - Fd) / param["m"] + xm[2] * xm[1]
    dUy  = (zm[0]* ca.cos(delta) + Fxf * ca.sin(delta) +  zm[1] + Fb) / param["m"] - xm[2] * xm[0]
    dr   = (a * (zm[0] * ca.cos(delta) + Fxf * ca.sin(delta)) - b * zm[1]) / param['Izz']
    
    dx   = ca.cos(xm[5]) * xm[0] - ca.sin(xm[5]) * xm[1]
    dy   = ca.sin(xm[5]) * xm[0] + ca.cos(xm[5]) * xm[1]
    dyaw = xm[2]
    xdot = ca.vertcat(dUx, dUy, dr, dx, dy, dyaw)

    xkp1 = xdot * h + xm
    Fun_dynmaics_dt = ca.Function('f_dt', [xm, um, zm], [xkp1])

    # Enforce constraints for auxiliary variable z[0] = Fyf to match actual tire forces for consistency.
    alg  = ca.vertcat(zm[0] - Fyf, zm[1] - Fyr) ##maybe
    Fun_alg = ca.Function('alg', [xm, um, zm], [alg])
    
    ###################### MPC variables ######################
    x = ca.MX.sym('x', (Dim_state, N + 1))
    u = ca.MX.sym('u', (Dim_ctrl, N))
    z = ca.MX.sym('z', (Dim_aux, N))
    p = ca.MX.sym('p', (Dim_state, 1))

    ###################### MPC constraints start ######################
    ## MPC equality constraints ##
    cons_dynamics = []
    for k in range(N):
        xkp1 = Fun_dynmaics_dt(x[:, k], u[:, k], z[:, k])
        Fy2  = Fun_alg(x[:, k], u[:, k], z[:, k])
        for j in range(Dim_state):
            cons_dynamics.append(x[j, k+1] - xkp1[j])
        for j in range(2):
            cons_dynamics.append(Fy2[j])
    
    ## MPC inequality constraints ##
    # G(x) <= 0
    cons_ineq = []

    ## state / inputs limits:
    ## Refer to section 5 of the notebook 
    for k in range(N):
        cons_ineq.append(2 - x[0, k])  # Minimal longitudinal speed (Ux >= 2 m/s)
        cons_ineq.append(u[0, k] - param["Peng"] / x[0, k])  # Engine power limits (Fx <= Peng/Ux)
        cons_ineq.append(1 - ((x[3, k] - 500) / 10)**2 - (x[4, k] / 10)**2)  # Collision avoidance (ellipse constraint)

    ## friction cone constraints
    for k in range(N):
        Ux_k = x[0, k]
        Uy_k = x[1, k]
        r_k  = x[2, k]
        Fx, delta = u[0, k], u[1, k]
        af, ar =  get_slip_angle(Ux_k, Uy_k, r_k, delta, param=param)
        Fzf, Fzr = normal_load(Fx=Fx, param=param)
        Fxf, Fxr = chi_fr(Fx=Fx)

        Fyf = tire_model_ctrl(af, Fzf, Fxf, C_alpha=param["C_alpha_f"], mu=param['mu_f'])
        Fyr = tire_model_ctrl(ar, Fzr, Fxr, C_alpha=param["C_alpha_r"], mu=param['mu_r'])

        Fyf_z = z[0, k]   # explicit front lateral force variable
        Fyr_z = z[1, k]   # explicit rear lateral force variable
        z_muf = z[2, k]   # front friction slack
        z_mur = z[3, k]   # rear friction slack

        cons_ineq.append(Fyf_z**2 + Fxf**2 - (param['mu_f'] * Fzf)**2 - z_muf**2)
        cons_ineq.append(Fyr_z**2 + Fxr**2 - (param['mu_r'] * Fzr)**2 - z_mur**2)

    print(len(cons_ineq))
    ###################### MPC cost start ######################
    ## cost function design for DRAG RACING
    J = 0.0
    
    # Terminal cost: MAXIMIZE final x position (negative because we minimize J)
    w_x_terminal = -10000.0  # Negative weight to maximize x
    w_y_terminal = 1000.0    # Penalize lateral deviation
    w_phi_terminal = 100.0   # Penalize heading error
    w_Uy_terminal = 10.0     # Penalize lateral velocity

    J += w_x_terminal * x[3, N]  # Maximize final x position
    J += w_y_terminal * x[4, N]**2  # Minimize lateral deviation from y=0
    J += w_phi_terminal * x[5, N]**2  # Keep heading straight (phi=0)
    J += w_Uy_terminal * x[1, N]**2  # Minimize lateral velocity
    
    ## Stage cost: encourage forward progress and staying near centerline
    w_x_stage = -100.0      # Encourage forward motion at each stage
    w_y_stage = 500.0       # Stay near y=0
    w_phi_stage = 50.0      # Keep heading straight
    w_Uy_stage = 5.0        # Minimize lateral velocity
    w_r_stage = 10.0        # Minimize yaw rate (keep straight)
    w_delta_stage = 50.0    # Penalize excessive steering

    ## road tracking 
    for k in range(N):
        # Maximize forward distance
        J += w_x_stage * x[3, k]
        
        # Stay near centerline y=0
        J += w_y_stage * x[4, k]**2
        
        # Keep heading straight (phi ≈ 0)
        J += w_phi_stage * x[5, k]**2
        
        # Minimize lateral motion
        J += w_Uy_stage * x[1, k]**2
        J += w_r_stage * x[2, k]**2
        
        # Minimize steering input (want to go straight)
        J += w_delta_stage * u[1, k]**2
 
    ## Excessive slip angle / friction
    for k in range(N):
        Fx = u[0, k]
        delta = u[1, k]
        af, ar = get_slip_angle(x[0, k], x[1, k], x[2, k], delta, param=param)
        Fzf, Fzr = normal_load(Fx, param)
        Fxf, Fxr = chi_fr(Fx)

        xi = 0.85
        F_offset = 2000   ## A slacked ReLU function using only sqrt()
        Fyf_max_sq = (param["mu_f"] * Fzf)**2 - (0.999 * Fxf)**2
        Fyf_max_sq = (ca.sqrt( Fyf_max_sq**2 + F_offset) + Fyf_max_sq) / 2
        Fyf_max = ca.sqrt(Fyf_max_sq)

        ## Modified front slide slip angle
        alpha_mod_f = ca.arctan(3 * Fyf_max / param["C_alpha_f"] * xi)

        Fyr_max_sq = (param["mu_r"] * Fzr)**2 - (0.999 * Fxr)**2
        Fyr_max_sq = (ca.sqrt( Fyr_max_sq**2 + F_offset) + Fyr_max_sq) / 2
        Fyr_max = ca.sqrt(Fyr_max_sq)

        ## Modified rear slide slip angle
        alpha_mod_r = ca.arctan(3 * Fyr_max / param["C_alpha_r"] * xi)

        ## Limit friction penalty to avoid loss of control
        # Use ca.if_else as specified in requirements
        w_alpha = 5000.0  # Large weight for slip angle penalty
        J += w_alpha * ca.if_else(ca.fabs(af) >= alpha_mod_f, (ca.fabs(af) - alpha_mod_f)**2, 0)
        J += w_alpha * ca.if_else(ca.fabs(ar) >= alpha_mod_r, (ca.fabs(ar) - alpha_mod_r)**2, 0)
        
        # Heavily penalize slack variables for friction cone limits
        w_slack = 50000.0  # Very high weight to enforce friction constraints tightly
        J += w_slack * (z[2, k]**2 + z[3, k]**2)  # Penalize slack variables

    # Initial condition as parameters
    cons_init = [x[:, 0] - p]
    ub_init_cons = np.zeros((Dim_state, 1))
    lb_init_cons = np.zeros((Dim_state, 1))

    state_ub = np.array([ 1e2,  1e2,  1e2,  1e8,  1e8,  1e8])
    state_lb = np.array([-1e2, -1e2, -1e2, -1e8, -1e8, -1e8])
    
    ## Set the control limits for upper and lower bounds
    traction_force = 1e8
    ctrl_ub  = np.array([ traction_force,   param["delta_max"]])  # (traction force, max steering angle)
    ctrl_lb  = np.array([-traction_force, -param["delta_max"]])  # (braking force, min steering angle)

    aux_ub   = np.array([ 1e5,  1e5,  1e5,  1e5])
    aux_lb   = np.array([-1e5, -1e5, -1e5, -1e5])

    lb_dynamics = np.zeros((len(cons_dynamics), 1))
    ub_dynamics = np.zeros((len(cons_dynamics), 1))

    lb_ineq = np.zeros((len(cons_ineq), 1)) - 1e9
    ub_ineq = np.zeros((len(cons_ineq), 1))

    ub_x = np.matlib.repmat(state_ub, N + 1, 1)
    lb_x = np.matlib.repmat(state_lb, N + 1, 1)
    ub_u = np.matlib.repmat(ctrl_ub, N, 1)
    lb_u = np.matlib.repmat(ctrl_lb, N, 1)
    ub_z = np.matlib.repmat(aux_ub, N, 1)
    lb_z = np.matlib.repmat(aux_lb, N, 1)

    lb_var = np.concatenate((lb_u.reshape((Dim_ctrl * N, 1)), 
                             lb_x.reshape((Dim_state * (N+1), 1)),
                             lb_z.reshape((Dim_aux * N, 1))
                             ))

    ub_var = np.concatenate((ub_u.reshape((Dim_ctrl * N, 1)), 
                             ub_x.reshape((Dim_state * (N+1), 1)),
                             ub_z.reshape((Dim_aux * N, 1))
                             ))

    vars_NLP   = ca.vertcat(u.reshape((Dim_ctrl * N, 1)), x.reshape((Dim_state * (N+1), 1)), z.reshape((Dim_aux * N, 1)))
    cons_NLP = cons_dynamics + cons_ineq + cons_init
    cons_NLP = ca.vertcat(*cons_NLP)
    lb_cons = np.concatenate((lb_dynamics, lb_ineq, lb_init_cons))
    ub_cons = np.concatenate((ub_dynamics, ub_ineq, ub_init_cons))

    prob = {"x": vars_NLP, "p":p, "f": J, "g":cons_NLP}

    return prob, N, vars_NLP.shape[0], cons_NLP.shape[0], p.shape[0], lb_var, ub_var, lb_cons, ub_cons