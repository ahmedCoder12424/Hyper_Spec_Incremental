import pandas as pd
import numpy as np
import os, collections

from sklearn import metrics
from joblib import Parallel, delayed
import tqdm


def read_parquet(file_name):
    ids = pd.read_parquet(file_name)

    ids['sequence'] = ids['sequence'].str.replace('L', 'I')

    if 'scan_identifier' in ids.columns:
        ids.drop('identifier', inplace=True, axis=1)
        ids.rename(columns={'scan_identifier':'identifier'}, inplace=True)

    print("Read parquet file {} successfully!".format(file_name))
    return ids


def get_clusters_falcon(filename, ids, PXD=None):
    print("Evaluating: ", filename)

 
    cluster_labels = pd.read_parquet(filename)
                
    if PXD is not None:
        cluster_labels = cluster_labels.assign(
            identifier="mzspec:"+PXD+":"+cluster_labels.identifier+":scan:"+cluster_labels.scan.map(str))

    if ids is not None:
        cluster_labels = pd.merge(cluster_labels,
                                  ids[['identifier', 'sequence']],
                                  'left', 'identifier')        

        cluster_labels['sequence'] = (
            cluster_labels['sequence'] + '/' +
            cluster_labels['precursor_charge'].astype(str))

    # Handle noise spectra
    idx_noise = cluster_labels['cluster'] == -1
    num_noise = idx_noise.sum()
    if num_noise:
        new_cluster_start = cluster_labels['cluster'].max()+1
        new_cluster_end = new_cluster_start+num_noise
        cluster_labels.loc[idx_noise, ['cluster']] = list(np.arange(new_cluster_start, new_cluster_end))

    print(cluster_labels)
    print(cluster_labels['sequence'].value_counts())
    return cluster_labels


def get_clusters_maracluster(filename, ids=None):
    print("Evaluating: ", filename)
    cluster_labels = (pd.read_csv(filename, sep='\t',
                                  names=['filename', 'scan', 'cluster'])
                      .dropna(how='all'))
    cluster_labels['identifier'] = (
        'mzspec:PXD000561:'
        + cluster_labels['filename'].apply(
            lambda fn: os.path.splitext(os.path.basename(fn))[0])
        + ':scan:' + cluster_labels['scan'].astype(str))
    
    cluster_labels = cluster_labels[['identifier', 'cluster']]
    
    if ids is not None:
        cluster_labels = (pd.merge(cluster_labels,
                                   ids[['identifier', 'precursor_charge',
                                        'precursor_mz', 'sequence']],
                                   'left', 'identifier')
                           .dropna(subset=['precursor_charge']))

        cluster_labels['precursor_charge'] = \
            cluster_labels['precursor_charge'].astype(int)
        cluster_labels['sequence'] = (
            cluster_labels['sequence'] + '/' +
            cluster_labels['precursor_charge'].astype(str))

    print(cluster_labels)
    return cluster_labels
    
    
def get_clusters_mscluster(dir_name, ids=None):
    print("Evaluating: ", dir_name)
    clusters, cluster_i = [], -1
    for filename in os.listdir(dir_name):
        if filename.endswith('.clust'):
            with open(os.path.join(dir_name, filename)) as f_in:
                for line in f_in:
                    if line.startswith('mscluster'):
                        cluster_i += 1
                    elif not line.isspace():
                        splits = line.split('\t')
                        file_i = int(splits[1])
                        spectrum_i = int(splits[2])
                        clusters.append((file_i, spectrum_i, cluster_i))
    cluster_labels = pd.DataFrame(clusters, columns=['file_i', 'spectrum_i',
                                                     'cluster'])
    if ids is not None:
        cluster_labels = (pd.merge(cluster_labels, ids,
                                   'left', ['file_i', 'spectrum_i'])
                          .dropna(subset=['precursor_charge'])
                          [['identifier', 'cluster', 'precursor_charge',
                            'precursor_mz', 'sequence']])
        cluster_labels['precursor_charge'] = \
            cluster_labels['precursor_charge'].astype(int)
        cluster_labels['sequence'] = (
            cluster_labels['sequence'] + '/' +
            cluster_labels['precursor_charge'].astype(str))
    
    print(cluster_labels)
    return cluster_labels


def get_clusters_mscrush(dir_name, ids=None):
    print("Evaluating: ", dir_name)
    cluster_labels = []
    for filename in os.listdir(dir_name):
        if filename.endswith('.txt'):
            clusters_file = pd.read_csv(os.path.join(dir_name, filename),
                                        sep='\t')
            clusters_file['Titles'] = clusters_file['Titles'].str.split('|')
            clusters_file = clusters_file.explode('Titles')
            clusters_file['identifier'] = ('mzspec:PXD000561:'
                                           + clusters_file['Titles'])
            clusters_file = clusters_file.rename(columns={'ID': 'cluster'})
            clusters_file = clusters_file[['identifier', 'cluster']]
            
            if len(cluster_labels) > 0 and len(clusters_file) > 0:
                clusters_file['cluster'] += cluster_labels[-1].iat[-1, 1] + 1

            if len(clusters_file) > 0:
                cluster_labels.append(clusters_file)
    cluster_labels = pd.concat(cluster_labels, ignore_index=True)
    
    if ids is not None:
        cluster_labels = (pd.merge(cluster_labels,
                                   ids[['identifier', 'precursor_charge',
                                        'precursor_mz', 'sequence']],
                                   'left', 'identifier')
                           .dropna(subset=['precursor_charge']))
        cluster_labels['precursor_charge'] = \
            cluster_labels['precursor_charge'].astype(int)
        cluster_labels['sequence'] = (
            cluster_labels['sequence'] + '/' +
            cluster_labels['precursor_charge'].astype(str))
    print(cluster_labels)
    return cluster_labels


def get_clusters_spectracluster(filename, ids=None):
    print("Evaluating: ", filename)
    identifiers, clusters, cluster_i = [], [], -1
    with open(filename) as f_in:
        for line in f_in:
            if line.startswith('=Cluster='):
                cluster_i += 1
            elif line.startswith('SPEC'):
                fn_start_i = line.find('interim/') + len('interim/')
                fn_stop_i = line.find('.mgf', fn_start_i)
                scan_start_i = line.find('scan=') + len('scan=')
                scan_stop_i = line.find('\t', scan_start_i)
                identifiers.append(f'mzspec:PXD000561:'
                                   f'{line[fn_start_i:fn_stop_i]}:scan:'
                                   f'{line[scan_start_i:scan_stop_i]}')
                clusters.append(cluster_i)
    cluster_labels = pd.DataFrame({'identifier': identifiers,
                                   'cluster': clusters})
    if ids is not None:
        cluster_labels = (pd.merge(cluster_labels,
                                   ids[['identifier', 'precursor_charge',
                                        'precursor_mz', 'sequence']],
                                   'left', 'identifier')
                          .dropna(subset=['precursor_charge']))
        cluster_labels['precursor_charge'] = \
            cluster_labels['precursor_charge'].astype(int)
        cluster_labels['sequence'] = (
            cluster_labels['sequence'] + '/' +
            cluster_labels['precursor_charge'].astype(str))
    
    print(cluster_labels)
    return cluster_labels



def _count_majority_label_mismatch(labels):
    labels_assigned = labels.dropna()
    if len(labels_assigned) <= 1:
        return 0
    else:
        return len(labels_assigned) - labels_assigned.value_counts().iat[0]


def evaluate_clusters(clusters, min_cluster_size=None, max_cluster_size=None, charges=None):
    clusters = clusters.copy()

    # Handle noise spectra
    idx_noise = clusters['cluster'] == -1
    num_noise = idx_noise.sum()
    if num_noise:
        new_cluster_start = clusters['cluster'].max()+1
        new_cluster_end = new_cluster_start+num_noise
        clusters.loc[idx_noise, ['cluster']] = list(np.arange(new_cluster_start, new_cluster_end))
  
    # Select spec. in charges and re-fine clustering labels
    if charges is not None:
        clusters = clusters[clusters['precursor_charge'].isin(charges)]

        base = 0
        for charge_i in charges:
            idx = clusters['precursor_charge']==charge_i
            clusters.loc[idx, 'cluster'] += base
            base = clusters['cluster'][idx].max()+1

    # Use consecutive cluster labels, skipping the noise points.    
    cluster_map = clusters['cluster'].value_counts(dropna=False)
    if -1 in cluster_map.index:
        cluster_map = cluster_map.drop(index=-1)

    cluster_map = (cluster_map.to_frame().reset_index().reset_index()
                   .rename(columns={'index': 'old', 'level_0': 'new'})
                   .set_index('old')['new'])
    cluster_map = cluster_map.to_dict(collections.defaultdict(lambda: -1))
    clusters['cluster'] = clusters['cluster'].map(cluster_map)
    

    # Only consider clusters with specific minimum (inclusive) and/or
    # maximum (exclusive) size.
    cluster_counts = clusters['cluster'].value_counts(dropna=False)
    if min_cluster_size is not None:
        clusters.loc[clusters['cluster'].isin(cluster_counts[
            cluster_counts < min_cluster_size].index), 'cluster'] = -1
    if max_cluster_size is not None:
        clusters.loc[clusters['cluster'].isin(cluster_counts[
            cluster_counts >= max_cluster_size].index), 'cluster'] = -1


    # Compute cluster evaluation measures.
    # Reassign noise points to singleton clusters.
    noise_mask = clusters['cluster'] == -1
    num_noise = noise_mask.sum()
    num_clustered = len(clusters) - num_noise
    prop_clustered = (len(clusters) - num_noise) / len(clusters)

    clusters_ident = clusters.dropna(subset=['sequence'])
    clusters_ident_non_noise = (clusters[~noise_mask]
                                .dropna(subset=['sequence']))

    # The number of incorrectly clustered spectra is the number of PSMs that
    # differ from the majority PSM. Unidentified spectra are not considered.
    prop_clustered_incorrect = sum(Parallel(n_jobs=-1)(
        delayed(_count_majority_label_mismatch)(clust['sequence'])
        for _, clust in clusters[~noise_mask].groupby('cluster')))
    prop_clustered_incorrect /= len(clusters_ident_non_noise)


    # Purity

    # Homogeneity measures whether clusters contain only identical PSMs.
    # This is only evaluated on non-noise points, because the noise cluster
    # is highly non-homogeneous by definition.
    homogeneity = metrics.homogeneity_score(clusters_ident_non_noise['sequence'], clusters_ident_non_noise['cluster'])
    
    # Completeness measures whether identical PSMs are assigned to the same
    # cluster.
    # This is evaluated on all PSMs, including those clustered as noise.
    completeness = metrics.completeness_score(clusters_ident['sequence'], clusters_ident['cluster'])

    return (num_clustered, num_noise,
            prop_clustered, prop_clustered_incorrect,
            homogeneity, completeness)


def eval_single(cluster_labels, charges, min_cluster_sizes):
    min_cluster_size, max_cluster_size = min_cluster_sizes

    num_clustered, num_noise, \
        prop_clustered, prop_clustered_incorrect, \
        homogeneity, completeness = \
            evaluate_clusters(cluster_labels, min_cluster_size,
                            max_cluster_size, charges)
    
    return (charges,
            min_cluster_size, max_cluster_size,
            num_clustered, num_noise,
            prop_clustered, prop_clustered_incorrect,
            homogeneity, completeness)
        
        
def run_evaluation(cluster_labels, charges, min_cluster_sizes):
    with Parallel(n_jobs=3) as parallel_pool:
        eval_table = parallel_pool(
            delayed(eval_single)(c_i, charges, min_cluster_sizes)\
                for c_i in tqdm.tqdm(cluster_labels))

    return eval_table

    
def get_cluster_size_distribution(
    clusters, tool, pep_sequences, cluster_size_intervals, min_cluster_size):
    # Method 1
    peptide_clusters = []
    for p_i in pep_sequences:
        for cluster in clusters.loc[clusters['sequence']==p_i, 'cluster'].unique():
            sequence_counts = clusters.loc[clusters['cluster']==cluster, 'sequence'].value_counts(dropna=False)
          
            if sequence_counts.sum() < cluster_size_intervals[0][0]:
                continue
      
            num_correct = sequence_counts[p_i]
            num_unidentified = (sequence_counts[None]
                            if None in sequence_counts else 0)
            num_incorrect = sequence_counts.sum() - num_correct - num_unidentified

            # Only consider clusters where this is the majority peptide.
            if num_correct > num_incorrect:
                cluster_size = num_correct + num_incorrect + num_unidentified
                for min_interval_size, max_interval_size in cluster_size_intervals:
                    if (max_interval_size is None
                            and min_interval_size <= cluster_size):
                        interval = f'{min_interval_size}+'
                        break
                    elif min_interval_size <= cluster_size < max_interval_size:
                        interval = f'{min_interval_size}-{max_interval_size}'
                        break

                peptide_clusters.append([tool, p_i, interval, num_correct,
                                            num_unidentified, num_incorrect])
    
    return peptide_clusters
            

    # Method 2
    hist_peptide = {}
    for p_i in pep_sequences:
        cluster_counts = clusters.loc[clusters['sequence']==p_i, 'cluster'].value_counts()

        # Filter noise
        cluster_counts = cluster_counts[cluster_counts>=min_cluster_size]

        bins = np.array([2, 5, 20, 100, 500, 5000])
        dist = np.zeros(len(bins)).astype(np.int32)

        for i in range(len(bins)-1):
            dist[i] = np.sum(cluster_counts[(cluster_counts>=bins[i]) & (cluster_counts<=bins[i+1])])
        dist[-1] = np.sum(cluster_counts[cluster_counts>bins[i]])
        hist_peptide[p_i] = np.vstack([bins, dist])
    
    return hist_peptide


def get_cluster_size_ecf(clusters, tool, min_cluster_size):
    # Method 2
    cluster_counts = clusters.loc[:, 'cluster'].value_counts()

    # Filter noise
    cluster_counts = cluster_counts[cluster_counts>=min_cluster_size]
    return cluster_counts.to_numpy()
    

def assign_falcon_representative(cluster_labels, representatives):
    cluster_labels = pd.merge(cluster_labels, 
                              representatives[['identifier', 'cluster']], 
                              'left', 'identifier')
                        
    cluster_labels = cluster_labels.assign(is_representative=True)
    idx = pd.isnull(cluster_labels['cluster_y'])
    cluster_labels.loc[idx, 'is_representative'] = False
    cluster_labels = cluster_labels.rename(columns= {'cluster_x':'cluster'}).drop(columns=['cluster_y'])

    return cluster_labels


