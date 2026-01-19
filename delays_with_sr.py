import os
import numpy as np  # NumPy package for arrays, random number generation, etc
import matplotlib.pyplot as plt  # For plotting
import itertools
import imageio
from tqdm import tqdm 
from spatial_regulation import *

plt.close('all')  # close all figures
with open("./params.json") as f:
    dict_params = json.load(f)
    network = SpatialReg(dict_params)


dist_stat = []
delay_stat = []
virtual_dist_stat = []
virtual_delay_stat = []
infty = (500, 500)
xMin = -50
xMax = 50
yMin = -50
yMax = 50


for n, PHI in enumerate(tqdm(network.Phi_list[:3])):
	linkPower = lambda l: network.power(norm(PHI[l[0]]-network.receivers[l[1]]))

	links = list(itertools.product(range(PHI.shape[0]), range(network.receivers.shape[0])))
	links_power_matrix = np.ones((PHI.shape[0], network.receivers.shape[0]))
	ranked_power_links = np.array(sorted(links, key=linkPower, reverse=True))

	PHI_t = [PHI]
	history = []

	for i, x in enumerate(PHI):
		for j, y in enumerate(network.receivers):
			links_power_matrix[i,j] = network.power(norm(x-y))

	history = np.zeros(links_power_matrix.shape)

	distance = [0] * PHI.shape[0]
	virtual_distance = []
	delay = [0] * PHI.shape[0]
	virtual_delays = []

	for i, (x,y) in enumerate(ranked_power_links):
		

		if any(history[x, :]):
			continue

		for link in ranked_power_links[:i]:

			if any(history[link[0], :]):
				continue
			
			power_list_j = links_power_matrix[:, link[1]]
			lower_power_index = power_list_j < links_power_matrix[*link]
			higher_power_index = power_list_j > links_power_matrix[*link]

			I = power_list_j[lower_power_index].sum()
			link_distance = norm(PHI[link[0]] - network.receivers[link[1]])
			sinr = network.SINR(link_distance, I)
			d = network.m / np.log2(1 + sinr)

			virtual_delays.append(d)
			virtual_distance.append(link_distance)

			if dB(sinr) > network.gamma_star and all(history[higher_power_index, link[1]]):
				#if n == 0:
				#	new_PHI = PHI_t[-1].copy()
				#	new_PHI[link[0]] = np.array(infty)
				#	PHI_t.append(new_PHI)
				history[*link] = 1
				links_power_matrix[link[0],:] = np.zeros(network.receivers.shape[0])
				if d > delay[link[0]]:
					distance[link[0]] = link_distance
					delay[link[0]] = d

	dist_stat.append(distance)
	delay_stat.append(delay)
	virtual_dist_stat.append(virtual_distance)
	virtual_delay_stat.append(virtual_delays)

	#if n == 0:
	#	path = os.path.join(os.getcwd(), dict_params['matern'])
	#	img_path = os.path.join(path, 'tmp')
	#	if not os.path.exists(img_path):
	#		os.makedirs(img_path)
#
	#	frames = []
	#	for t, PP in enumerate(PHI_t):
	#		plt.scatter(PP[:, 0], PP[:, 1], marker='o', color='blue')
	#		plt.scatter(network.receivers[:, 0], network.receivers[:, 1], marker='^', color='red')
	#		plt.xlim(xMin, xMax)
	#		plt.ylim(yMin, yMax)
	#		plt.gca().set_aspect('equal', adjustable='box')
	#		plt.savefig(os.path.join(img_path, f'tmp_img_{t}.png'), transparent = False, facecolor = 'white')
	#		plt.close()
	#		image = imageio.v2.imread(os.path.join(img_path, f'tmp_img_{t}.png'))
	#		frames.append(image)
#
	#	imageio.mimsave(os.path.join(path, 'img.gif'), frames, fps = 20)

		#for file in os.listdir(img_path):
		#	if 'png' in file:
		#		os.remove(os.path.join(img_path, file))
		#os.rmdir(img_path)
	

distances = []
for distance, delay in zip(dist_stat, delay_stat):
	plt.scatter(distance, delay,color='red')

for distance, delay in zip(virtual_dist_stat, virtual_delay_stat):
	plt.scatter(distance, delay,  alpha=0.001, color='black')
	distances += distance

distances = sorted(distances)

delays_bounds = [network.delay_bound(dd) for dd in distances]
plt.plot(distances, delays_bounds, color='red', lw=2)

plt.yscale('log')
#plt.xlim(0, 100)
plt.savefig(os.path.join(os.environ['HOME'], network.path, network.source_path, 'SIC_delays.pdf'))
plt.show()

