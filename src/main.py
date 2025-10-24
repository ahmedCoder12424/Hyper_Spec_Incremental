import sys, gc, logging
gc.enable()

import numpy as np
from typing import Union, List
from config import * 

import tqdm
import pandas as pd

import hd_preprocess, hd_cluster

logger = logging.getLogger('HyperSpec')
#import os, sys
#sys.path.append(os.path.join(os.path.dirname(__file__), "../HDLouvain-2"))

#import louvain_py
#result = louvain_py.run_louvain("train_data.csv", k=15)
#print(result)


# @profile
def main(args: Union[str, List[str]] = None) -> int:
    # Configure logging.
    logging.captureWarnings(True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(
        '{asctime} {levelname} [{name}/{processName}] {module}.{funcName} : '
        '{message}', style='{'))
    root.addHandler(handler)
    
    # Disable dependency non-critical log messages.
    logging.getLogger('numpy').setLevel(logging.WARNING)
    logging.getLogger('numba').setLevel(logging.WARNING)
    logging.getLogger('cupy').setLevel(logging.WARNING)
    logging.getLogger('joblib').setLevel(logging.WARNING)

    # Load the configuration.
    config.parse(args)
    logger.debug('input_filepath= %s', config.input_filepath)
    print("config.input_filepath", config.input_filepath)
    # logger.debug('work_dir = %s', config.work_dir)
    # logger.debug('overwrite = %s', config.overwrite)
    logger.debug('checkpoint = %s', config.checkpoint)
    logger.debug('representative_mgf = %s', config.representative_mgf)
    logger.debug('cpu_core_preprocess = %s', config.cpu_core_preprocess)
    logger.debug('cpu_core_cluster = %s', config.cpu_core_cluster)
    logger.debug('batch_size = %d', config.batch_size)
    logger.debug('use_gpu_cluster = %s', config.use_gpu_cluster)

    logger.debug('min_peaks = %d', config.min_peaks)
    logger.debug('min_mz_range = %.2f', config.min_mz_range)
    logger.debug('min_mz = %.2f', config.min_mz)
    logger.debug('max_mz = %.2f', config.max_mz)
    logger.debug('remove_precursor_tol = %.2f', config.remove_precursor_tol)
    logger.debug('min_intensity = %.2f', config.min_intensity)
    logger.debug('max_peaks_used = %d', config.max_peaks_used)
    logger.debug('scaling = %s', config.scaling)

    logger.debug('hd_dim = %d', config.hd_dim)
    logger.debug('hd_Q = %d', config.hd_Q)
    logger.debug('hd_id_flip_factor = %.1f', config.hd_id_flip_factor)
    logger.debug('cluster_charges = %s', config.cluster_charges)

    logger.debug('precursor_tol = %.2f %s', *config.precursor_tol)
    logger.debug('rt_tol = %s', config.rt_tol)
    logger.debug('cluster_alg = %s', config.cluster_alg)
    logger.debug('fragment_tol = %.2f', config.fragment_tol)
    logger.debug('eps = %.3f', config.eps)

#incremental config
    logger.debug('init_data=%s',config.init_data)
    logger.debug('static_cluster_file=%s',config.static_cluster_file)
    logger.debug('incr_data=%s',config.incr_data)
    logger.debug('incre_eps=%.3f',config.incre_eps)
    logger.debug('incre_ratio=%.3f',config.incre_ratio)
    logger.debug('incre_batch_size=%d',config.incre_batch_size)
    logger.debug('incre_mode=%s',config.incre_mode)
    
    # Restore checkpoints
    print("INCRE MODE", config.incre_mode)
    if(not config.incre_mode):
        spectra_meta_df, spectra_hvs = None, None
        if config.checkpoint:
            spectra_meta_df, spectra_hvs = hd_preprocess.load_checkpoint(
                config=config, logger=logger)
    #test comment
        if (spectra_meta_df is None) or (spectra_hvs is None):
            ###################### 1. Load and parse spectra files
            spectra_meta_df, spectra_mz, spectra_intensity = hd_preprocess.load_process_spectra_parallel(config=config, logger=logger)
            logger.info("Preserve {} spectra for cluster charges: {}".format(len(spectra_meta_df), config.cluster_charges))
        
            ###################### 2 HD Encoding for spectra
            spectra_hvs = hd_cluster.encode_spectra(
                spectra_mz=spectra_mz, spectra_intensity=spectra_intensity, config=config, logger=logger)

            # Save meta and encoding data
            if config.checkpoint:
                hd_preprocess.save_checkpoint(
                    spectra_meta=spectra_meta_df, spectra_hvs=spectra_hvs, 
                    config=config, logger=logger)

    if (config.incre_mode):
        
        spectra_meta_df, spectra_hvs, prev_spectra_meta_df, prev_spectra_hvs  = None, None, None, None
    

        #previous results
        prev_spectra_meta_df, prev_spectra_hvs = hd_preprocess.load_initial_datasets(config, logger)

        #load clustering results
        cluster_results = hd_preprocess.load_clustering_result(config=config, logger=logger)
        print(cluster_results)
        #new data
    

        clusters_p, count_p = np.unique(cluster_results['cluster'].to_numpy(), return_counts=True)

        print(len(clusters_p), len(cluster_results),len(cluster_results['cluster'].to_numpy()))
       # sys.exit(0
        spectra_meta_df, spectra_hvs = hd_preprocess.load_incr_data(config, logger)
        print(spectra_meta_df["bucket"].unique())
        common_buckets = np.intersect1d(
        spectra_meta_df["bucket"].unique(),
            prev_spectra_meta_df["bucket"].unique()
        )
        print("Common buckets:", common_buckets)
        print("Number of common buckets:", len(common_buckets))
        print("number rows with bucket  2723", prev_spectra_meta_df.index[prev_spectra_meta_df["bucket"] == 2723])
        
        print(cluster_results.head())
        

    if (config.incre_mode):
        cluster_df = pd.DataFrame()
        for prec_charge_i in tqdm.tqdm(config.cluster_charges):
            # Select spectra with cluster charge
            idx = spectra_meta_df['precursor_charge']==prec_charge_i
            spec_df_by_charge = spectra_meta_df.loc[idx]
           # print("SELECETED rows of meta_new")
            prev_idx = prev_spectra_meta_df['precursor_charge']==prec_charge_i
           # print("SELECETED row of meta_old")
            prev_spec_df_by_charge = prev_spectra_meta_df.loc[prev_idx]
            logger.info("Start clustering Charge {} with {} spectra".format(prec_charge_i, len(spec_df_by_charge)))
            #print("STARTING CLUSTERING")
            if(len(spec_df_by_charge) == 0):
                continue
            cluster_labels_per_charge, cluster_representatives_per_charge = hd_cluster.cluster_spectra_incr(
                spectra_by_charge_df=spec_df_by_charge, encoded_spectra_hv=spectra_hvs[idx], prev_spectra_by_charge_df = prev_spec_df_by_charge,
                prev_encoded_spectra_hv=prev_spectra_hvs[prev_idx], prev_cluster_results=cluster_results[prev_idx],
                config=config, logger=logger)


           #print("length of previous_cluster_results", len(cluster_results[prev_idx]))
           # print("lengt of cluster results from function", len(cluster_labels_per_charge), len(cluster_representatives_per_charge))
          
           #print("cluster_labels")
           # print(len(cluster_labels_per_charge))
           # print("cluster_reps_per_charge")
           # print(len(cluster_representatives_per_charge))

            spec_df_by_charge = pd.concat([prev_spec_df_by_charge, spec_df_by_charge], ignore_index=True)
            #print("length of concatted clustering table", len(spec_df_by_charge))
            spec_df_by_charge = spec_df_by_charge.assign(
                cluster=list(cluster_labels_per_charge),
                is_representative=list(cluster_representatives_per_charge))

            cluster_df = pd.concat([cluster_df, spec_df_by_charge])

    else:

        ###################### 3. Cluster for each charge
        cluster_df = pd.DataFrame()
        meta_60_40_train, hvs_60_40_train  = hd_preprocess.load_datasets("60_40_dataset","train", logger)
       #print("switching to 60_40")
       # print("len of hvs", len(spectra_hvs))
      #  spectra_hvs = hvs_60_40_train
        #print("len of hvs", len(spectra_hvs))
       # spectra_meta_df = meta_60_40_train
        for prec_charge_i in tqdm.tqdm(config.cluster_charges):
            # Select spectra with cluster charge
            idx = spectra_meta_df['precursor_charge']==prec_charge_i
            spec_df_by_charge = spectra_meta_df.loc[idx]

            logger.info("Start clustering Charge {} with {} spectra".format(prec_charge_i, len(spec_df_by_charge)))
            if(len(spec_df_by_charge) == 0):
                continue 
            cluster_labels_per_charge, cluster_representatives_per_charge = hd_cluster.cluster_spectra(
                spectra_by_charge_df=spec_df_by_charge, encoded_spectra_hv=spectra_hvs[idx],
                config=config, logger=logger)

            spec_df_by_charge = spec_df_by_charge.assign(
                cluster=list(cluster_labels_per_charge), 
                is_representative=list(cluster_representatives_per_charge))
        
            cluster_df = pd.concat([cluster_df, spec_df_by_charge])
      
    clusters_p, count_p = np.unique(cluster_df['cluster'].to_numpy(), return_counts=True)
    print(cluster_df.head())
    
    hd_preprocess.export_cluster_results(
        spectra_df=cluster_df, config=config, logger=logger)


if __name__ == "__main__":
    main()

