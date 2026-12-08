from SkyNet import NetworkOptions, HelmholtzEOS, NuclideLibrary, \
    REACLIBReactionLibrary, ReactionType, LeptonMode, SkyNetScreening, ReactionNetwork, \
    NetworkConvergenceCriterion, PiecewiseLinearFunction, Homologous, \
    NeutrinoReactionLibrary, NeutrinoHistoryBlackBody, NeutrinoSpecies
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from tqdm.auto import tqdm
import numpy as np
import h5py
import os

from osnap.config import CONFIG
import astropy.units as u
from osnap import units

odb_to_skynet_naming = {
    "neutrons": "n",
    "protons": "p",
    "deuterium": "d",
    "tritium": "t"
}

skynet_to_odb_naming = {
    v: k for k, v in odb_to_skynet_naming.items()
}

def load_reaction_libraries(nuclib, opts):
    """Load the reaction libraries specified in the configuration file.
    
    Args:
        nuclib (NuclideLibrary): The nuclide library to use for the reaction network.
        opts (NetworkOptions): The options to use for the reaction network.

    Returns:
        list: A list of the loaded reaction libraries.
    """
    
    reactionLibraries = []

    if CONFIG["STRONG_REACTION_LIB"] != "":
        reactionLibraries.append(
            REACLIBReactionLibrary(CONFIG["STRONG_REACTION_LIB"], ReactionType.Strong, True, 
                                   LeptonMode.TreatAllAsDecayExceptLabelEC, 
                                   "Strong reactions", nuclib, opts, True, True))
     
    if CONFIG["WEAK_REACTION_LIB"] != "":
        reactionLibraries.append(
            REACLIBReactionLibrary(CONFIG["WEAK_REACTION_LIB"], ReactionType.Weak, False,
                                   LeptonMode.TreatAllAsDecayExceptLabelEC,
                                   "Weak reactions", nuclib, opts, True, True))
    
    if CONFIG["SYM_NEUTRON_FISSION_LIB"] != "":
        reactionLibraries.append(
            REACLIBReactionLibrary(CONFIG["SYM_NEUTRON_FISSION_LIB"], ReactionType.Strong, False, 
                                   LeptonMode.TreatAllAsDecayExceptLabelEC,
                                   "Symmetric neutron induced fission with 0 neutrons emitted", 
                                   nuclib, opts, True, True))

    if CONFIG["SPONTANEOUS_FISSION_LIB"] != "":
        reactionLibraries.append(
            REACLIBReactionLibrary(CONFIG["SPONTANEOUS_FISSION_LIB"], ReactionType.Strong, False, 
                                   LeptonMode.TreatAllAsDecayExceptLabelEC,
                                   "Spontaneous fission", nuclib, opts, True, True))

    # if CONFIG["NEUTRINO_REACTION_LIB"] != "":
    #     reactionLibraries.append(
    #         NeutrinoReactionLibrary(CONFIG["NEUTRINO_REACTION_LIB"], "weak capture rates", nuclib, opts))
        
    return reactionLibraries


def setup_network(isotopes, late_times):
    """
    Does the initial setup for a SkyNet reaction network, loading all libraries and creating 
    the network object. Must call create_network() (using the returned arguments) to create a 
    new network for each tracer since SkyNet retains network state with no way to reset.
    
    Args:
        isotopes (list): A list of isotopes to include in the network.
        late_times (bool): Whether to set up this network is being run at late times. If true, \
                           the maximum timestep is reduced and self-heating is enabled.
        
    Returns:
        tuple: A list of isotopes that were successfully loaded, the mass numbers of those isotopes, \
               and a tuple containing all arguments needed to create the network.
    """

    # Remove isotopes that are not in the nuclide library
    usable_isotope_mask = np.ones_like(isotopes, dtype=bool)
    with open(CONFIG["NUCLIDE_LIB"], 'r', encoding='utf-8') as f:
        winv_isotopes = [line.strip() for line in f]
        for i, iso in enumerate(isotopes):
            if iso not in winv_isotopes:
                print(f"Warning: Isotope {iso} is not in the supplied nuclide library, so it will be ignored.")
                usable_isotope_mask[i] = False
                
    # Load the Nuclide Library
    nuclib = NuclideLibrary.CreateFromWinv(CONFIG["NUCLIDE_LIB"], isotopes[usable_isotope_mask])

    # Configuration options for the network
    opts = NetworkOptions()
    opts.ConvergenceCriterion = NetworkConvergenceCriterion.Mass
    opts.MassDeviationThreshold = 1.0E-10
    opts.IsSelfHeating = late_times 
    opts.EnableScreening = True
    opts.DisableStdoutOutput = CONFIG["LOG_LEVEL"] < 2
    if not(late_times):
        opts.MaxDt = 0.010

    # Create the reaction network
    reactionLibraries = load_reaction_libraries(nuclib, opts)
    screen = SkyNetScreening(nuclib)
    helm = HelmholtzEOS(CONFIG["HELMHOLTZ_EOS"])
    net = ReactionNetwork(nuclib, reactionLibraries, helm, screen, opts)
            
    # Read species and mass numbers in the actual network's internal order.
    network_nuclib = net.GetNuclideLibrary()
    network_isotopes = np.asarray(network_nuclib.Names(), dtype=str)
    A = np.asarray(network_nuclib.As(), dtype=int)
    Z = np.asarray(network_nuclib.Zs(), dtype=int)

    # Report requested species that the network removed.
    for iso in isotopes[usable_isotope_mask]:
        if iso not in network_isotopes:
            print(
                f"WARNING: Isotope {iso} does not exist in the supplied "
                "reaction libraries, so it will be ignored."
            )

    network_args = (nuclib, reactionLibraries, helm, screen, opts)
    return network_isotopes, A, Z, network_args


def create_network(nuclib, reactionLibraries, helm, screen, opts):
    """
    Create a reaction network with the given libraries, equation of state, screening, and options. \
    It's necessary to do this for each tracer since SkyNet retains the network state and has no way \
    to reset. Call setup_network() to get the arguments needed for this function.
    
    Args:
        nuclib (NuclideLibrary): The nuclide library to use for the reaction network.
        reactionLibraries (list): A list of the loaded reaction libraries.
        helm (HelmholtzEOS): The Helmholtz equation of state to use for the reaction network.
        screen (SkyNetScreening): The screening to use for the reaction network.
        opts (NetworkOptions): The options to use for the reaction network.
    
    Returns:
        ReactionNetwork: A new reaction network object.
    """
    return ReactionNetwork(nuclib, reactionLibraries, helm, screen, opts)


def get_initial_composition(data, tracer_mass, network_isotopes, A):
    
    initial_composition = data.read_group("initial_composition")
    initial_masses = data.read("progenitor", "enclosed_mass").value[:]
    
    initial_network = initial_composition.keys()
    isotope_ids = np.zeros(len(initial_network), dtype=int)

    for i, iso in enumerate(initial_network):
        
        # Ensure each isotope's name is in the SkyNet naming convention
        isotope = odb_to_skynet_naming[iso] if iso in odb_to_skynet_naming else iso
            
        # If this isotope is also in the SkyNet network, get its index in the isotopes list
        if isotope in network_isotopes:
            isotope_ids[i] = np.where(network_isotopes == isotope)[0][0]
        
        # If it's not in the SkyNet network isotopes list, print a warning
        else:
            print(f"WARNING: Progenitor isotope {iso} is not in the SkyNet network and will be ignored.")
            isotope_ids[i] = -1
    
    # Interpolation
    initY = np.zeros((len(tracer_mass), len(network_isotopes)))
    for i, iso in enumerate(initial_network):
        
        # Gets the mass fractions for each isotope that is part of the network
        if isotope_ids[i] > -1:
            values = initial_composition[iso].value[:]
            
            # Checks for and replaces infinite and NaN values in the initial composition
            inf_values = np.count_nonzero(np.isinf(values))
            nan_values = np.count_nonzero(np.isnan(values))
            if inf_values > 0:
                print(f"WARNING: The initial composition contains {inf_values}/{len(values)} infinite values for isotope {iso}. Infinite values will be replaced with {CONFIG['NAN_FILL']}.")
            if nan_values > 0:
                print(f"WARNING: The initial composition contains {nan_values}/{len(values)} NaN values for isotope {iso}. NaN values will be replaced with {CONFIG['NAN_FILL']}.")
            values = np.nan_to_num(values, nan=CONFIG["NAN_FILL"], posinf=CONFIG["NAN_FILL"])
                
            # Interpolate the mass fractions for this isotope at this mass element, ensuring no negative values
            for m, mass in enumerate(tracer_mass):
                initY[m, isotope_ids[i]] = max(np.interp(mass, initial_masses, values), 0.0)
        
    # Normalize the composition by the total mass fractions for this mass element
    # TODO: Add a warning to the user if significant normalization is required
    for m, mass in enumerate(tracer_mass):
        if np.sum(initY[m, :]) > 0:
            initY[m, :] /= (np.sum(initY[m, :]) * A)

    return initY


def run_skynet(data, saved_timesteps = CONFIG["SAVED_TIMESTEPS"]):
    """
    Perform nucleosynthesis on a set of tracers using SkyNet.
    """
    
    # Determines where the SkyNet output files will be stored
    os.makedirs(CONFIG["SKYNET_OUTPUT_FOLDER"], exist_ok = True)
    output_filepath = CONFIG["SKYNET_OUTPUT_FOLDER"] + "/" + CONFIG["MODEL_NAME"]

    # Grab the tracer data from the ODB file
    tracer_mass = data.read("tracers", "enclosed_mass")
    tracer_time = data.read("tracers", "time")
    tracer_temp = data.read("tracers", "temperature").to_value(u.GK)
    tracer_dens = data.read("tracers", "density").to_value(u.g / u.cm**3)
    #tracer_radius = data.read("tracers", "radius").to_value(u.cm)
    
    # Raise an error if trying to stop nucleosynthesis before the end of the original simulation
    if CONFIG["NUCLEO_END_TIME"] < tracer_time.value[-1]:
        raise ValueError(f"NUCLEO_END_TIME ({CONFIG['NUCLEO_END_TIME']}) must be greater than \
            or equal to the maximum tracer time ({tracer_time.value[-1]}).")
    
    # Determine how many workers can be used for parallelization
    tracer_count = len(tracer_mass)
    max_threads = CONFIG["MAX_THREADS"] if CONFIG["MAX_THREADS"] > 0 else 999999
    max_workers = min(max_threads, os.cpu_count() or 1, tracer_count)
    print("Using", max_workers, "parallel workers.")
    
    # Load the isotopes file
    with open(CONFIG["ISOTOPES_FILE"], 'r', encoding='utf-8') as f:
        isotopes = np.array([line.strip().replace("\n", "") for line in f])
        
    # Get the stripped isotope list and the arguments needed to create the network for each tracer
    isotopes, A, Z, network_args = setup_network(isotopes, late_times = False)
    isotopes, A, Z, late_network_args = setup_network(isotopes, late_times = True)
    
    # Get the initial composition for each tracer
    init_composition = get_initial_composition(data, tracer_mass.value[:], isotopes, A)
    
    # Create a grid of times at which to save the abundances
    if saved_timesteps <= 1:
        time_grid = np.array([float(CONFIG["NUCLEO_END_TIME"])])
    else:
        log_spaced_times = np.logspace(np.log10(1e-16), np.log10(CONFIG["NUCLEO_END_TIME"]), num = saved_timesteps - 1)
        time_grid = np.concatenate(([1e-20], log_spaced_times))

    # Create the data cube that will store the abundances for each isotope, at each time step, in each tracer
    data_cube = np.zeros((len(isotopes), saved_timesteps, tracer_count))
            
    # For tracking progress of every worker
    bar_format = 'Processing Tracers: |{bar}| {percentage:3.1f}%'
    progress_bar = tqdm(total = tracer_count, bar_format = bar_format, leave = True)
    prev_progress = 0.0

    # Initialize worker processes to parallelize nucleosynthesis calculations
    with ProcessPoolExecutor(max_workers = max_workers, initializer = init_worker, 
                             initargs = (tracer_time.value, init_composition, network_args, late_network_args)) as executor:
            
        # Submit a separate process for each tracer
        futures = []
        for mass_element in range(tracer_count):
            future = executor.submit(process_tracer, mass_element, tracer_temp[:, mass_element],
                                     tracer_dens[:, mass_element], output_filepath, time_grid)
            futures.append(future)
        
        # Update the progress bar and process any completed futures
        pending = set(futures)
        while pending:
            done, pending = wait(pending, return_when = FIRST_COMPLETED)
            
            for each in done:
                if each.exception() is not None:
                    print(f"Tracer {futures.index(each)} raised an exception: {each.exception()}")

            # Update the progress bar
            progress = round(tracer_count - len(pending), 1)
            if progress - prev_progress > 0:
                progress_bar.update(progress - prev_progress)
                prev_progress = progress
            
            # Process each completed future, collating the results
            for future in done:
                mass_element, results = future.result()
                data_cube[:, :, mass_element] = results
            
                # Delete the SkyNet output files since we're done extracting the data
                if not CONFIG["KEEP_SKYNET_OUTPUT"]:
                    try:
                        for suffix in (".h5", ".log", "_late.h5", "_late.log"):
                            os.remove(output_filepath + "_" + str(mass_element) + suffix)
                    except OSError:
                        pass
                    
        progress_bar.close()

    # Deletes the SkyNet output folder if the user doesn't want to keep it
    if not CONFIG["KEEP_SKYNET_OUTPUT"]:
        try:
            os.remove(output_filepath)
        except OSError:
            pass

    # Rearrange the data cube into a dictionary of isotopes and return
    results = []
    for i, iso in enumerate(isotopes):
        iso_name = skynet_to_odb_naming.get(iso, iso)
        result = units.Variable(iso_name, data_cube[i, :, :], "mass fraction", "Average")
        results.append(result)
    time_variable = units.Variable("time", time_grid, "s", "Average")
    return results, time_variable, tracer_mass, A, Z

def init_worker(tracer_time, comp, network_args, late_network_args):
    
    global tracer_t, init_composition, net_args, late_net_args
    tracer_t = tracer_time
    # tracer_fnue = tracers["fnue"].values
    # tracer_fnua = tracers["fnua"].values
    # tracer_enue = tracers["enue"].values
    # tracer_enua = tracers["enua"].values
    init_composition = comp
    net_args = network_args
    late_net_args = late_network_args

def process_tracer(mass_element, temperature, density, output_filepath, time_grid):
    
    global tracer_t, init_composition, net_args, late_net_args
    tracer_file_path = output_filepath + "_" + str(mass_element)
    
    # Create a new network for this tracer since SkyNet retains the network state and has no way to reset
    network = create_network(*net_args)
    late_network = create_network(*late_net_args)
        
    # Starts SkyNet evolution only after the tracer drops below NSE temperatures
    # TODO: Currently, if a tracer never leaves NSE, it will not evolve at all here.
    #       I think we should use EvolveFromNSE() in this case
    start_time_index = 0
    start_time = tracer_t[0] + 1.0e-20
    above_NSE = temperature > CONFIG["NSE_TEMP"]
    if np.sum(above_NSE) > 0:
        start_time_index = np.where(above_NSE)[0][-1] + 1
        if start_time_index >= len(tracer_t):
            start_time_index = 0
        start_time = tracer_t[start_time_index]
        #print(f"Tracer {mass_element} starts in NSE. Starting nucleosynthesis at {start_time:.4e} s.")
        
    # Load the neutrino history
    # if np.nanmax(tracer_enue[:5, mass_element]) > 0.0 and np.nanmax(tracer_fnue[:5, mass_element]) > 0.0:
    
    #     # Chemical Potentials, zero since neutrinos are not coupled to mass
    #     etas = np.zeros((len(tracer_t), 2))
        
    #     # Calculating neutrino luminosities from their fluxes
    #     area = 4 * np.pi * tracer_radii[:, mass_element] * tracer_radii[:, mass_element]
    #     LNU = np.zeros((len(tracer_t), 2))
    #     LNU[:, 0] = tracer_fnue[:, mass_element] * area * 1e51
    #     LNU[:, 1] = tracer_fnua[:, mass_element] * area * 1e51
        
    #     # Calculating neutrino temperatures from their energies
    #     # Uses the mean neutrino energy for a Fermi-Dirac distribution with zero chemical potential: <E> = 3.15137 kT
    #     k = 8.61733262e-2 # Boltzmann constant in MeV/GK
    #     ENU = np.zeros((len(tracer_t), 2))
    #     ENU[:, 0] = tracer_enue[:, mass_element] / (3.15137 * k)
    #     ENU[:, 1] = tracer_enua[:, mass_element] / (3.15137 * k)

    #     nuHist = NeutrinoHistoryBlackBody.CreateTimeDependent(
    #         tracer_t[start_time_index:], tracer_radii[start_time_index:, mass_element], 
    #         [ NeutrinoSpecies.NuE, NeutrinoSpecies.AntiNuE ],
    #         ENU[start_time_index:,:], etas[start_time_index:,:], LNU[start_time_index:,:], False)
    #     network.LoadNeutrinoHistory(nuHist.MakeSharedPtr())
    
    guard_end = np.nextafter(tracer_t[-1] + 2.0 * net_args[-1].MaxDt, np.inf)
    guard_times = np.append(tracer_t, guard_end)
    guard_density = np.append(density, density[-1])
    guard_temperature = np.append(temperature, temperature[-1])
    
    # Create functions for density and temperature evolution
    density_evolution = PiecewiseLinearFunction(guard_times, guard_density, True)
    temperature_evolution = PiecewiseLinearFunction(guard_times, guard_temperature, True)
    
    # Evolve the network with the initial composition and the trajectory data
    output = network.Evolve(init_composition[mass_element], start_time, tracer_t[-1], 
                            temperature_evolution, density_evolution, tracer_file_path)
    
    # Continue evolution with self-heating and run until everything has decayed to stability
    density_continuation = Homologous(output.DensityVsTime()[-1], output.Times()[-1])
    output = late_network.EvolveSelfHeatingWithInitialTemperature(
        output.FinalY(), output.Times()[-1], time_grid[-1], 
        output.TemperatureVsTime()[-1], 
        density_continuation, tracer_file_path + "_late"
    )
    
    # If we're only saving the last timestep, skip loading the SkyNet output files
    if len(time_grid) == 1:
        final_Y = np.asarray(output.FinalY())
        final_A = np.asarray(output.A())
        return mass_element, (final_Y * final_A)[:, None]
        
    # Loads the SkyNet output files to collate results
    with h5py.File(tracer_file_path + ".h5", "r") as initial_results:
        with h5py.File(tracer_file_path + "_late.h5", "r") as later_results:
        
            # Y is a 2D array of shape (n_time_steps, n_isotopes)
            # So, transposing it gives us an array of shape (n_isotopes, n_time_steps)
            Y = np.concat([initial_results["Y"][:].T, later_results["Y"][:].T], axis = 1)
            A = np.concat([initial_results["A"][:], later_results["A"][:]])
            time = np.concat([initial_results["Time"][:], later_results["Time"][:]])

            # Create an array of abundances for each isotope and time step
            results = np.zeros((Y.shape[0], len(time_grid)))
            for t in range(len(time_grid)):
                
                # Find the closest output time step to this point in the time grid
                later_times = np.argwhere(time >= time_grid[t])
                index = len(time) - 1 if len(later_times) == 0 else later_times[0][0]

                # If this point in the time grid is closer to the previous output time step, use that instead
                if index > 0 and np.abs(time[index] - time_grid[t]) > np.abs(time[index - 1] - time_grid[t]):
                    index -= 1
                
                # Y is the fraction of atoms that are a given isotope, so multiplying by A gives us the mass fraction of that isotope
                for n in range(Y.shape[0]):
                    results[n, t] = Y[n, index] * A[n]

    return mass_element, results
