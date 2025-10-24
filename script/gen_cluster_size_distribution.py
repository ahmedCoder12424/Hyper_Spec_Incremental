# %%
from read_func import *
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Avoid Qt/X11; render directly to file
import matplotlib.pyplot as plt
from matplotlib_venn import venn3_unweighted
from setting import *
from matplotlib_venn import venn3


plt.style.use("seaborn-colorblind")
plt.rcParams.update(params)
    
#ids_file = '/home/capybara/ms-dataset/PXD000561/kim2014_ids.parquet'
#ids_file = '/home/zheyu/hyperspec/Hyper-Spec/script/hek293_ids.parquet'
ids_file = '../hek293_ids.parquet'
#PXD = 'PXD000561'
PXD ='USI000000'
charges = [2, 3]
min_cluster_sizes = (2, None)

#mode = 'convert_parquet'
#mode = 'analyze_cluster_size'
mode = 'analyze_oms'
#mode = 'cluster_size_ecf'
#mode = 'analyze_oms_fpr'

# Read clustering results from the different tools.
#BASE = '/home/zheyu/hyperspec/Hyper-Spec/1468dataset/'
BASE = '../1468dataset/'
path = {
    #'GLEAMS': BASE+'GLEAMS_PXD000561_ep_0.25_cluster.parquet',
    'HyperSpec': '../output_60_40.csv.parquet'  #BASE+'output_baseline_0.27.csv.parquet',
    # 'HyperSpec': BASE+'output_baseline_0.27.csv.parquet',
#    'HyperSpec': BASE+'output_baseline_0.27_initial_0.6_increeps_0.31.csv.parquet',
#    'HyperSpec': BASE+'output_baseline_0.27_initial_0.7_increeps_0.31.csv.parquet',
 #   'HyperSpec': BASE+'output_baseline_0.27_initial_0.8_increeps_0.31.csv.parquet',
  #  'HyperSpec': BASE+'output_baseline_0.27_initial_0.9_increeps_0.31.csv.parquet',

    #'falcon': BASE+'PXD000561_falcon_ep_0.2.csv',
    #'msCRUSH': BASE+'PXD000561_mscrush_5',
    #'MaRaCluster': BASE+'PXD000561_maracluster.clusters_p30.tsv',
    #'spectra-cluster': BASE+'PXD000561_spectra-cluster_0.txt',
    #'MS-Cluster': BASE+'PXD000561_mscluster_0',
}


# path = {
    # 'msCRUSH': '/home/capybara/MS-Tools/msCRUSH/bin/cluster',
    # 'MaRaCluster': './benchmark_results/PXD000561_maracluster.clusters_p30.tsv',
# }


# %%
if mode == 'convert_parquet':
    ids = read_parquet(ids_file)

    #path_c=BASE+'output_baseline_0.27.csv.parquet'
   # path_c=BASE+'output_baseline_0.27_initial_0.6_increeps_0.31.csv.parquet'
    #path_c=BASE+'output_baseline_0.27_initial_0.7_increeps_0.31.csv.parquet'
    #path_c=BASE+'output_baseline_0.27_initial_0.9_increeps_0.31.csv.parquet'
    path_c =  '../output_60_40.csv.parquet' 
    tool_clusters = {
        # 'HyperSpec': get_clusters_falcon(
        #     BASE+'output_baseline_0.27.csv.parquet', ids, PXD),
        'HyperSpec': get_clusters_falcon(
            path_c, ids, PXD),
        # 'HyperSpec': get_clusters_falcon(
        #     BASE+'output_baseline_0.27_initial_0.9_increeps_0.31.csv.parquet', ids, PXD),
        




        # 'GLEAMS': get_clusters_falcon(
            # path['GLEAMS'], ids, PXD),
        # 'falcon': get_clusters_falcon(
            # path['falcon'], ids, None),
        # 'msCRUSH': get_clusters_mscrush(
            # path['msCRUSH'], ids),
        # 'MaRaCluster': get_clusters_maracluster(
            # path['MaRaCluster'], ids),
        # 'spectra-cluster': get_clusters_spectracluster(
        #     path['spectra-cluster'], ids),
        # 'MS-Cluster': get_clusters_mscluster(
        #     path['MS-Cluster'], ids),
    }

    for tool, clusters in tool_clusters.items():        
        if tool == 'falcon':
            representatives = pd.read_parquet(
                path['falcon'][:-4]+'_representatives.parquet')
            tool_clusters[tool] = assign_falcon_representative(clusters, representatives)
            tool_clusters[tool].value_counts()
        
        print(tool_clusters[tool])
        
       # Convert to Parquet file
        tool_clusters[tool].to_parquet(path_c+'.convert.parquet', compression='snappy')

# %% 
if mode == 'analyze_cluster_size':
    path = {
        # 'HyperSpec': BASE+'PXD000561_HyperSpec_complete_ep_0.25.parquet',
         'HyperSpec': '../output_60_40.csv.parquet.convert',
              'HERP-0.7': '../1468dataset/output_baseline_0.27_initial_0.7_increeps_0.31.csv.parquet.convert',
        # 'GLEAMS': BASE+'GLEAMS_PXD000561_ep_0.25_cluster.parquet',
        # 'falcon': BASE+'PXD000561_falcon_ep_0.05.csv',
        # 'msCRUSH': BASE+'PXD000561_mscrush_5',
        # 'MaRaCluster': BASE+'PXD000561_maracluster.clusters_p30.tsv',
        # 'spectra-cluster': BASE+'PXD000561_spectra-cluster_0.txt',
       #'MS-Cluster': BASE+'PXD000561_mscluster_0',
    }
    
    
    cluster_labels = {}
    for t_i in tqdm.tqdm(path, desc='Read Parquet'):
        cluster_labels[t_i] = pd.read_parquet(path[t_i]+'.parquet')

        # Filter charges
        if charges is not None:
            cluster_labels[t_i] = cluster_labels[t_i][cluster_labels[t_i]['precursor_charge'].isin(charges)]
            
        print(cluster_labels[t_i])
    

    # %% Extract cluster size distribution
    cluster_size_intervals = [(2, 5), (5, 20), (20, 100), (100, 500), (500, 5000), (5000, None)]
    top_freq_peptide = {}
    peptide_clusters = []
    for t_i in tqdm.tqdm(path, desc='Analyze data'):
        # Extract top frequent peptides
        # top_freq_peptide[t_i] = cluster_labels[t_i]['sequence'].value_counts()[:15].to_dict()
        # print(top_freq_peptide[t_i].keys())
        
        # Top-10 frequent peptides:
        pep_sequences = [
            'VATVSIPR/2', 'SYEIPDGQVITIGNER/2', 
            'IGEHNIDVIEGNEQFINAAK/3', 'ISSPATINSR/2', 
            'VAPEEHPVIITEAPINPK/3', 'FIASVSTVITSK/2', 
            'VGAHAGEYGAEAIER/2', 'IIIPGEIAK/2', 
            'VGAHAGEYGAEAIER/3', 'AGFAGDDAPR/2',
        ]
        
        # Extract cluster size distribution
        for i in get_cluster_size_distribution(cluster_labels[t_i], t_i, pep_sequences, cluster_size_intervals, 2):
            peptide_clusters.append(i)
    
    peptide_clusters = pd.DataFrame(peptide_clusters, columns=[
        'tool', 'peptide', 'interval', 'num_correct', 'num_unidentified', 'num_incorrect']).sort_values(['tool', 'interval'])
    peptide_clusters['num_total'] = peptide_clusters['num_correct'] + \
        peptide_clusters['num_unidentified'] + peptide_clusters['num_incorrect']
        
    peptide_clusters_grouped = pd.concat(
        [
            peptide_clusters,
            pd.DataFrame([(tool, peptide, interval, 0, 0, 0) 
                          for tool in peptide_clusters['tool'].unique() 
                          for peptide in peptide_clusters['peptide'].unique() 
                          for interval in peptide_clusters['interval'].unique()], 
                         columns=[
                          'tool', 'peptide', 'interval', 
                          'num_correct', 'num_unidentified', 'num_incorrect'])
        ], 
        ignore_index=True)

    peptide_clusters_grouped = (peptide_clusters_grouped
                                .sort_values(['tool', 'peptide', 'interval'])
                                .groupby(['tool', 'peptide', 'interval'], sort=False)
                                [['num_correct', 'num_unidentified',
                                  'num_incorrect']].apply(sum)
                                .reset_index())

    print(peptide_clusters_grouped)
    
    # Convert to CSV file
    peptide_clusters_grouped.to_csv('cluster_size_distribution.csv', index=False)

elif mode == 'analyze_oms':
    # %% Read cluster labels
    path_oms = {        
        'HyperSpec': '../output_60_40.csv.parquet.convert.parquet',
       #'HERP-0.6': '../1468dataset/output_baseline_0.27_initial_0.6_increeps_0.31.csv.parquet.convert.parquet',
        'HERP-0.7': '../1468dataset/output_baseline_0.27_initial_0.7_increeps_0.31.csv.parquet.convert.parquet',
        'HERP-0.9': '../1468dataset/output_baseline_0.27_initial_0.9_increeps_0.31.csv.parquet.convert.parquet'
    }

    cluster_labels, cluster_labels_no_singletons = {}, {}
    for t_i in tqdm.tqdm(path_oms, desc='Read Parquet'):
        cluster_labels[t_i] = pd.read_parquet(path_oms[t_i])

        # remove singletons
        label_counts = cluster_labels[t_i]['cluster'].value_counts()
        non_noise_labels = label_counts[label_counts>1].index
        cluster_labels_no_singletons[t_i] = cluster_labels[t_i].loc[cluster_labels[t_i]['cluster'].isin(non_noise_labels)]
        
        # Filter charges
        if charges is not None:
            cluster_labels[t_i] = cluster_labels[t_i][cluster_labels[t_i]['precursor_charge'].isin(charges)]
    
    
    set_names = []
    representatives, representatives_no_singletons = {}, {}
    for t_i in tqdm.tqdm(path_oms, desc='Read Parquet'):
        representatives[t_i] = cluster_labels[t_i].loc[cluster_labels[t_i]['is_representative']==True]
        
        representatives_no_singletons[t_i] = cluster_labels_no_singletons[t_i].loc[cluster_labels_no_singletons[t_i]['is_representative']==True]

        set_names.append(t_i)
        
    print( representatives)   
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    charges = [2, 3]
    for i, c_i in enumerate(charges):
        set_array, set_array_no_singletons = [], []
        for t_i in tqdm.tqdm(path_oms, desc='Read Parquet'):
            set_array.append(
                set(representatives[t_i].loc[representatives[t_i]['precursor_charge']==c_i, 'sequence'].astype(str).tolist()))
            set_array_no_singletons.append(
                set(representatives_no_singletons[t_i].loc[representatives_no_singletons[t_i]['precursor_charge']==c_i, 'sequence'].astype(str).tolist()))

       #print(set_array_no_singletons)
       # print(set_names)
        venn3(set_array_no_singletons, set_names, ax=axs[i])
        axs[i].set_title('({}) Charge {}'.format(chr(ord('`')+i+1), c_i))

    fig.tight_layout()
    fig.savefig(f'figure_venn_oms_no_single.pdf', bbox_inches='tight')
    
    set1, set2, set3 = set_array_no_singletons
    name1, name2, name3 = set_names  # unpack the labels

    print("Set sizes:")
    print(f"{name1} only:", len(set1 - set2 - set3))
    print(f"{name2} only:", len(set2 - set1 - set3))
    print(f"{name3} only:", len(set3 - set1 - set2))

    print("\nPairwise overlaps:")
    print(f"{name1} ∩ {name2}:", len(set1 & set2) - len(set1 & set2 & set3))
    print(f"{name1} ∩ {name3}:", len(set1 & set3) - len(set1 & set2 & set3))
    print(f"{name2} ∩ {name3}:", len(set2 & set3) - len(set1 & set2 & set3))

    print("\nTriple overlap:")
    print(f"{name1} ∩ {name2} ∩ {name3}:", len(set1 & set2 & set3))
    

elif mode == 'cluster_size_ecf':
    path = {
    #    'HyperSpec': BASE+'PXD000561_HyperSpec_complete_ep_0.25.parquet',
        'HyperSpec': '../output_60_40.csv.parquet.convert',
        'HERP-0.7': '../1468dataset/output_baseline_0.27_initial_0.7_increeps_0.31.csv.parquet.convert'
       #'GLEAMS': BASE+'GLEAMS_PXD000561_ep_0.25_cluster.parquet',
       # 'falcon': BASE+'PXD000561_falcon_ep_0.05.csv',
       # 'msCRUSH': BASE+'PXD000561_mscrush_5',
       # 'MaRaCluster': BASE+'PXD000561_maracluster.clusters_p30.tsv',
       # 'spectra-cluster': BASE+'PXD000561_spectra-cluster_0.txt',
       # 'MS-Cluster': BASE+'PXD000561_mscluster_0',
    }
    
    
    cluster_labels, cluster_dist = {}, {}
    for t_i in tqdm.tqdm(path, desc='Read Parquet'):
        cluster_labels[t_i] = pd.read_parquet(path[t_i]+'.parquet')

        # Filter charges
        if charges is not None:
            cluster_labels[t_i] = cluster_labels[t_i][cluster_labels[t_i]['precursor_charge'].isin(charges)]
            
        cluster_size_dist = get_cluster_size_ecf(cluster_labels[t_i], t_i, 2)
        
        print(cluster_size_dist)
        
        with open(f'cluster_dist_{t_i}.npy', 'wb') as f:
            np.save(f, cluster_size_dist)

elif mode == 'analyze_oms_fpr':
    # %% Read cluster labels
    path_oms = {
                #    'HyperSpec': BASE+'PXD000561_HyperSpec_complete_ep_0.25.parquet',
        'HyperSpec': '../output_60_40.csv.parquet.convert',
        'HERP-0.7': '../1468dataset/output_baseline_0.27_initial_0.7_increeps_0.31.csv.parquet.convert'
      # 'HyperSpec': '../1468dataset/output_60_40.csv',
     #  'HyperSpec': BASE+'PXD000561_HyperSpec_complete_ep_0.3.parquet',
        # 'GLEAMS': BASE+'GLEAMS_PXD000561_ep_0.25_cluster.parquet',
      #  'falcon': BASE+'PXD000561_falcon_ep_0.2.csv',
    }
    
    cluster_labels, cluster_labels_no_singletons = {}, {}
    for t_i in tqdm.tqdm(path_oms, desc='Read Parquet'):
        cluster_labels[t_i] = pd.read_parquet(path_oms[t_i]+'.parquet')

        # remove singletons
        label_counts = cluster_labels[t_i]['cluster'].value_counts()
        non_noise_labels = label_counts[label_counts>1].index
        cluster_labels_no_singletons[t_i] = cluster_labels[t_i].loc[cluster_labels[t_i]['cluster'].isin(non_noise_labels)]
        
        # Filter charges
        if charges is not None:
            cluster_labels[t_i] = cluster_labels[t_i][cluster_labels[t_i]['precursor_charge'].isin(charges)]
    
    # Read ids results
    # ids_parquet_file = '/home/capybara/ms-dataset/PXD000561/kim2014_ids.parquet'
    # ids = read_parquet(ids_parquet_file)
    # ids = ids.dropna()
    # ids['sequence'] = (ids['sequence'] + '/' + ids['precursor_charge'].astype(str))
    # print(ids)
        
    representatives, representatives_no_singletons = {}, {}
    total_set = pd.DataFrame([])
    for t_i in tqdm.tqdm(path_oms, desc='Read Parquet'):
        representatives[t_i] = cluster_labels[t_i].loc[
            (cluster_labels[t_i]['is_representative']==True)&(pd.notna(cluster_labels[t_i]['sequence'])), 
            ['precursor_charge', 'identifier', 'cluster', 'sequence']]
        
        representatives_no_singletons[t_i] = cluster_labels_no_singletons[t_i].loc[
            (cluster_labels_no_singletons[t_i]['is_representative']==True)&(pd.notna(cluster_labels[t_i]['sequence'])),
            ['precursor_charge', 'identifier', 'cluster', 'sequence']
            ]

        representatives[t_i]['tool'] = t_i
        total_set = pd.concat([total_set, representatives[t_i]])
  
    print(total_set)
   
    # Generate false positive data
    
    # fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    charges = [2, 3]
    for i, c_i in enumerate(charges):
        subset_charge = total_set.loc[total_set['precursor_charge']==c_i].drop_duplicates(subset=['sequence'])
        
        print(subset_charge)
        
    #     set_array, set_array_no_singletons = [], []
    #     for t_i in tqdm.tqdm(path_oms, desc='Read Parquet'):
    #         set_array.append(
    #             set(representatives[t_i].loc[representatives[t_i]['precursor_charge']==c_i, 'sequence'].astype(str).tolist()))
    #         set_array_no_singletons.append(
    #             set(representatives_no_singletons[t_i].loc[representatives_no_singletons[t_i]['precursor_charge']==c_i, 'sequence'].astype(str).tolist()))
        
    #     venn = venn3_unweighted(set_array, set_names, ax=axs[i])
         # venn3_unweighted(set_array_no_singletons, set_names, ax=axs[i])
       
        # print(venn.get_label_by_id('010'))
        # print(venn.get_patch_by_id('010'))

        # axs[i].set_title('({}) Charge {}'.format(chr(ord('`')+i+1), c_i))

    # fig.tight_layout()
    # fig.savefig(f'figure_venn_oms.pdf', bbox_inches='tight')

       
       
   
   
    # for i, c_i in enumerate(charges):
        #  = list(set(representatives[t_i].loc[representatives[t_i]['precursor_charge']==c_i, 'sequence'].astype(str).tolist()))
    
        
    # eval_results = run_evaluation([cluster_labels['MaRaCluster']], charges, min_cluster_sizes)
    # print(eval_results)
