import matplotlib.pyplot as plt  # plotting library (Matplotlib) aliased as plt for image IO and plots
import numpy as np  # numerical library for arrays and vectorized operations
import random  # Python built-in random utilities used for sampling and randomness
import time  # time utilities used for measuring elapsed time
import os  # operating system utilities for filesystem interactions

def clamp(value, min_val=0, max_val=255):  # clamp helper: restrict values to a given range
    return np.clip(value, min_val, max_val)  # use numpy.clip to bound values element-wise

def create_individual(block_size, width, height, orig_array, is_red):  # create one chromosome representing image blocks
    num_rows = height // block_size  # number of block rows in the image
    num_cols = width // block_size  # number of block columns in the image
    block_avgs = orig_array.reshape(num_rows, block_size, num_cols, block_size, 3).mean(axis=1).mean(axis=2)  # reshape into blocks and compute mean RGB per block
    intensity = np.mean(block_avgs, axis=-1)  # compute grayscale intensity per block (mean across RGB channels)
    block_rgbs = np.zeros((num_rows, num_cols, 3), dtype=int)  # initialize block RGB array as integers
    red_mask = is_red  # boolean mask marking blocks that should be red-dominant
    gray_mask = ~is_red  # boolean mask marking blocks that should be grayscale
    block_rgbs[red_mask, 0] = intensity[red_mask].astype(int)  # set red channel for red blocks to intensity
    block_rgbs[gray_mask, :] = intensity[gray_mask, None].astype(int)  # set all channels for gray blocks to intensity
    noise = np.random.normal(0, 20, (num_rows, num_cols)).astype(int)  # generate integer Gaussian noise per block (std=20)
    block_rgbs[..., 0] += noise  # add noise to red channel across all blocks
    block_rgbs[gray_mask, 1] = block_rgbs[gray_mask, 0]  # for grayscale blocks, copy red channel to green
    block_rgbs[gray_mask, 2] = block_rgbs[gray_mask, 0]  # for grayscale blocks, copy red channel to blue
    block_rgbs[red_mask, 1] = 0  # zero green channel for red blocks to emphasize red
    block_rgbs[red_mask, 2] = 0  # zero blue channel for red blocks to emphasize red
    block_rgbs = clamp(block_rgbs)  # clamp all RGB values to valid byte range [0,255]
    return block_rgbs.flatten()  # flatten the 3D block RGB array into 1D chromosome vector

def generate_image(chromosome, block_size, width, height, num_rows, num_cols):  # convert chromosome back to full image array
    rgb_resh = chromosome.reshape(num_rows, num_cols, 3)  # reshape chromosome into (rows, cols, 3) RGB blocks
    if block_size == 1:  # if blocks are single pixels
        gen_array = rgb_resh.astype(np.uint8)  # directly use reshaped RGB values as image bytes
    else:
        r_up = np.kron(rgb_resh[..., 0], np.ones((block_size, block_size), dtype=int))  # expand red channel per block using Kronecker product
        g_up = np.kron(rgb_resh[..., 1], np.ones((block_size, block_size), dtype=int))  # expand green channel per block
        b_up = np.kron(rgb_resh[..., 2], np.ones((block_size, block_size), dtype=int))  # expand blue channel per block
        gen_array = np.stack([r_up, g_up, b_up], axis=-1).astype(np.uint8)  # stack expanded channels into HxWx3 image and cast to bytes
    return gen_array  # return generated image array as uint8

def fitness(chromosome, orig_array, block_size, width, height, num_rows, num_cols, creativity_weight=10000):  # compute fitness combining MSE and creativity term
    gen_array = generate_image(chromosome, block_size, width, height, num_rows, num_cols)  # render candidate image from chromosome
    diff = gen_array.astype(np.float32) - orig_array.astype(np.float32)  # compute per-pixel difference as floats
    mse = np.mean(diff ** 2)  # mean squared error between candidate and original image
    creativity_penalty = -creativity_weight / (mse + 1e-6)  # creativity term: negative inverse-scaled by mse (promotes uniqueness)
    return -mse + creativity_penalty  # return combined objective (higher is better: negative MSE plus creativity bonus)

def tournament_selection(population, fitnesses, tournament_size=5):  # select parents by tournament selection
    selected = []  # list to hold selected individuals
    pop_size = len(population)  # population size
    for _ in range(pop_size):  # repeat to select as many as population size
        candidates = random.sample(range(pop_size), tournament_size)  # pick random candidate indices for the tournament
        best = max(candidates, key=lambda x: fitnesses[x])  # choose candidate with highest fitness
        selected.append(population[best])  # append the winning individual to selected list
    return selected  # return selected parents

def crossover(parent1, parent2, num_rows, num_cols):  # uniform-block crossover between two parents
    p1_resh = parent1.reshape(num_rows, num_cols, 3)  # reshape parent1 to block grid
    p2_resh = parent2.reshape(num_rows, num_cols, 3)  # reshape parent2 to block grid
    choice = np.random.rand(num_rows, num_cols) < 0.5  # random boolean mask to choose blocks from parents
    child1 = np.where(choice[..., None], p1_resh, p2_resh)  # child1 takes blocks from p1 where mask True, else p2
    child2 = np.where(choice[..., None], p2_resh, p1_resh)  # child2 is complementary mix
    return child1.flatten(), child2.flatten()  # return flattened child chromosomes

def mutate(chromosome, mutation_rate=0.01, sigma=10, num_rows=None, num_cols=None, is_red=None):  # mutate chromosome by adding noise to red channel per-block
    chromosome = chromosome.copy()  # copy to avoid modifying original in-place
    rgb_resh = chromosome.reshape(num_rows, num_cols, 3)  # reshape to block grid with 3 channels
    mutate_mask = np.random.rand(num_rows, num_cols) < mutation_rate  # boolean mask of blocks to mutate
    num_mut = np.sum(mutate_mask)  # count how many blocks will be mutated
    if num_mut == 0:  # if nothing to mutate
        return chromosome  # return original copy unchanged
    noise = np.random.normal(0, sigma, num_mut).astype(int)  # generate integer Gaussian noise values for mutated blocks
    noise_full = np.zeros((num_rows, num_cols), dtype=int)  # create full-size noise array initialized to zero
    noise_full[mutate_mask] = noise  # place generated noise values into positions marked for mutation
    rgb_resh[..., 0] += noise_full  # apply noise to red channel only
    gray_mask = ~is_red  # mask for grayscale blocks
    red_mask = is_red  # mask for red-dominant blocks
    rgb_resh[gray_mask, 1] = rgb_resh[gray_mask, 0]  # sync green to red for grayscale blocks
    rgb_resh[gray_mask, 2] = rgb_resh[gray_mask, 0]  # sync blue to red for grayscale blocks
    rgb_resh[red_mask, 1] = 0  # zero green for red blocks
    rgb_resh[red_mask, 2] = 0  # zero blue for red blocks
    rgb_resh = clamp(rgb_resh)  # clamp values to valid range
    return rgb_resh.flatten()  # return mutated chromosome flattened

def run_ea(orig_array, image_index, run_index, name, block_size):  # main evolutionary algorithm run for a single image/run
    width, height = 512, 512  # fixed image dimensions used by the algorithm
    num_rows = height // block_size  # compute number of block rows
    num_cols = width // block_size  # compute number of block columns
    block_avgs_temp = orig_array.reshape(num_rows, block_size, num_cols, block_size, 3).mean(axis=1).mean(axis=2)  # compute block averages of original image
    is_red = (block_avgs_temp[:,:,0] > block_avgs_temp[:,:,1]) & (block_avgs_temp[:,:,0] > block_avgs_temp[:,:,2])  # boolean mask where red channel dominates in the original block
    pop_size = 300  # population size for EA
    max_time = 600  # maximum runtime in seconds for this EA run
    start_time = time.time()  # record start time

    population = [create_individual(block_size, width, height, orig_array, is_red) for _ in range(pop_size)]  # initialize population with individuals

    generations = []  # list to record generation indices
    avg_fitnesses = []  # history of average fitness per generation
    max_fitnesses = []  # history of max fitness per generation
    all_time_best = []  # list to keep best individuals seen so far

    gen = 0  # generation counter
    while time.time() - start_time < max_time:  # loop until time budget is exhausted
        fitnesses = [fitness(chrom, orig_array, block_size, width, height, num_rows, num_cols) for chrom in population]  # evaluate fitness for all individuals
        current_max = max(fitnesses)  # best fitness in current population
        current_avg = sum(fitnesses) / len(fitnesses)  # average fitness in current population

        generations.append(gen)  # record generation index
        avg_fitnesses.append(current_avg)  # record average fitness
        max_fitnesses.append(current_max)  # record max fitness

        for i in range(pop_size):  # add all current individuals to all-time-best candidate list
            all_time_best.append((fitnesses[i], population[i].copy()))  # store tuple (fitness, chromosome copy)
        all_time_best = sorted(all_time_best, key=lambda x: x[0], reverse=True)[:5]  # keep top-5 best seen so far

        parents = tournament_selection(population, fitnesses)  # select parents via tournament

        new_population = []  # prepare new population list
        for i in range(0, pop_size, 2):  # iterate parents in pairs
            p1 = parents[i]  # first parent
            p2 = parents[(i + 1) % pop_size]  # second parent (wrap-around)
            c1, c2 = crossover(p1, p2, num_rows, num_cols)  # produce two children via crossover
            new_population.append(mutate(c1, num_rows=num_rows, num_cols=num_cols, is_red=is_red))  # mutate child1 and add to new population
            if len(new_population) < pop_size:  # ensure we don't exceed pop_size
                new_population.append(mutate(c2, num_rows=num_rows, num_cols=num_cols, is_red=is_red))  # mutate child2 and add

        sorted_indices = sorted(range(pop_size), key=lambda x: fitnesses[x], reverse=True)  # indices sorted by fitness descending
        for elite in range(5):  # elitism: preserve top-5 individuals into the new population
            new_population[-(elite + 1)] = population[sorted_indices[elite]].copy()  # overwrite last slots with elite copies

        population = new_population  # replace old population with the new one
        gen += 1  # increment generation counter

    plt.figure(figsize=(8, 5))  # create a figure for fitness history plot
    plt.plot(generations, avg_fitnesses, 'b-', label='Average Fitness')  # plot average fitness per generation in blue
    plt.plot(generations, max_fitnesses, 'r-', label='Max Fitness')  # plot max fitness per generation in red
    plt.xlabel('Generation')  # x-axis label
    plt.ylabel('Fitness (adjusted -MSE)')  # y-axis label describing objective
    plt.title(f'Fitness over Generations (Image {image_index}, Run {run_index})')  # title includes image and run indices
    plt.legend()  # show legend
    plt.grid(True)  # enable grid for readability
    plt.savefig(f"plot_{image_index}_{run_index}.png", dpi=150, bbox_inches='tight')  # save plot to file with given DPI
    plt.close()  # close figure to free memory

    for z in range(5):  # save top-5 generated images observed during the run
        _, chrom = all_time_best[z]  # get chromosome of the z-th best
        gen_array = generate_image(chrom, block_size, width, height, num_rows, num_cols)  # render image from chromosome
        filename = f"{name}Output{image_index}_{run_index}_{z + 1}.jpg"  # construct output filename
        plt.imsave(filename, gen_array)  # save generated image as JPEG

    total_time = time.time() - start_time  # compute total elapsed time
    final_avg = avg_fitnesses[-1]  # final recorded average fitness
    final_max = max_fitnesses[-1]  # final recorded max fitness
    num_gens = gen  # number of generations completed
    print(
        f"Run {run_index} for image {image_index}: Time={total_time:.2f}s, Gens={num_gens}, AvgFit={final_avg:.2f}, MaxFit={final_max:.2f}")  # print run summary

if __name__ == "__main__":  # entry point guard: only run when script executed directly
    name = "EgorSavchenko"  # base name used for generated output files
    block_size = 1  # block size used for image tiling (1 means per-pixel)

    input_files = [f for f in os.listdir('.') if f.startswith('input') and f.endswith('.jpg')]  # gather input JPEG files starting with 'input'
    input_files.sort(key=lambda f: int(f[5:-4]))  # sort files by numeric index extracted from filename (assumes format input{N}.jpg)

    for input_file in input_files:  # iterate over each input file
        image_index = int(input_file[5:-4])  # parse numeric image index from filename
        print(f"Processing {input_file} (image {image_index})...")  # log which file is being processed
        orig_array = plt.imread(input_file)  # read image into numpy array using matplotlib
        if orig_array.max() <= 1.0:  # if image uses [0,1] float range
            orig_array = (orig_array * 255).astype(np.uint8)  # convert to [0,255] uint8 range

        run_index = 1  # single run index (can be changed for multiple runs)
        print(f"  Run {run_index}...")  # log run start
        run_ea(orig_array, image_index, run_index, name, block_size)  # execute evolutionary algorithm on image
    print("Done!")  # final completion message
