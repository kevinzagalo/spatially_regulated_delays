from spatial_regulation import *

with open("./params.json") as f:
    dict_params = json.load(f)
    network = SpatialReg(dict_params)

Phi = network.Phi_list[0]
zz = network.zz
sigma, rho, nu = zz
Phi = np.array(sorted(Phi[1:], key=norm))
beta_range = (2.1, 3, 5)

R_max = norm(Phi[-1])
R_min = norm(Phi[0])
r_range = np.linspace(R_min, R_max)


print(dB(network.SNR))

#for b, ls in zip(beta_range, ('solid', 'dotted', 'dashed')):
#    plt.plot(r_range, network.SIR_bound(r_range, b), color='black', label=r'$\beta =$' + str(b), ls=ls)
#plt.xlabel('Distance (m)')
#plt.ylabel(r'SINR bound (dB)')
#plt.legend()
#plt.savefig(os.path.join(os.environ['HOME'], network.path, network.source_path, f'distanceVSsinr.pdf'))
#plt.show()


def R_star(eta):
    a = 2 * network.zz[2] / (network.beta_star - 2)
    b = network.zz[1] / (network.beta_star - 1)
    c = network.zz[0] - 0.5/eta
    delta = b ** 2 - 4 * a * c
    if delta > 0:
        r = .5 * (-b + np.sqrt(delta)) / a
        return min(r, (0.5*network.SNR/eta)**(1/network.beta_star))
    else:
        return (0.5*network.SNR/eta)**(1/network.beta_star)

#for beta in beta_range:
SIR_star = lambda rr: network.SIR_bound(rr)
gamma_keep = list()
R_max_list = list()
for gamma_star in (-10,):
    tau = R_star(lin(gamma_star))
    print('tau=', tau)
    lattice_spacing = 20  #*1 Spacing between lattice points
    perturbation_std =(2*tau - lattice_spacing)/2 # Standard deviation of the perturbation
    # Define the size of the grid
    x_min, x_max = -100, 100
    y_min, y_max = -100, 100

    # Create a regular lattice of points
    x_coords = np.arange(x_min, x_max, lattice_spacing)
    y_coords = np.arange(y_min, y_max, lattice_spacing)
    xx, yy = np.meshgrid(x_coords, y_coords)
    lattice_points = np.c_[xx.ravel(), yy.ravel()]

    # Apply random perturbations
    np.random.seed(42)  # For reproducibility
    perturbations = perturbation_std * (2*np.random.uniform(size=lattice_points.shape)-1)
    perturbed_points = lattice_points + perturbations

    if not os.path.exists(f'./lattice'):
        os.mkdir(f'./lattice')
    np.savetxt(f'./lattice/lattice_{network.source_path}_{gamma_star}.txt', perturbed_points)

    plt.scatter(Phi[:, 0], Phi[:, 1], marker='.', facecolors='none', edgecolors='blue')

    ax = plt.gca()

    for y in perturbed_points:
        circle = plt.Circle(y, R_star(lin(gamma_star)), fill=True, alpha=lin(gamma_star), color='blue')
        ax.add_patch(circle)
    plt.scatter(perturbed_points[:, 0], perturbed_points[:, 1], marker='^', color='red')

    #plt.scatter(receivers[:, 0], receivers[:, 1], marker='^', color='red')
    #plt.scatter(Phi[:, 0], Phi[:, 1], marker='.', facecolors='none', edgecolors='white')
    plt.xlim(x_min+30, x_max-30)
    plt.ylim(y_min+30, y_max-30)
    plt.gca().set_box_aspect(1)
    #plt.title(f'gamma_star = {gamma_star}')
    plt.savefig(os.path.join("/Users/kzagalo/Work/papiers/Delay guarantees of space-time regulated multiple access random wireless networks (Copy)",'figures', f'coverage_{gamma_star}_dB.pdf'))
    plt.show()

    # n_grid = int(x_max-x_min)
    # a = np.zeros((n_grid, n_grid))
    # for i in range(n_grid):
    #     aa = np.array((i-n_grid/2, i-n_grid/2))
    #     a[i][i] = sum([network.loss(norm(aa - y)) / network.SIR_bound(norm(aa - y)) for y in perturbed_points])

    #     for j in range(i):
    #         aa =  np.array((i-n_grid/2,j-n_grid/2))
    #         a[i][j] = sum([network.loss(norm(aa - y)) / network.SIR_bound(norm(aa - y)) for y in perturbed_points])
    #         aa =  np.array((j-n_grid/2,i-n_grid/2))
    #         a[j][i] = sum([network.loss(norm(aa - y)) / network.SIR_bound(norm(aa - y)) for y in perturbed_points])

    # plt.imshow(a, cmap='hot', interpolation='nearest')
    # plt.show()