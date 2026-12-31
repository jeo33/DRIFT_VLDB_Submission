import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
def plot_data_from_file(file_path):
    data = pd.read_csv(file_path, header=None)
    rep_size=len(set(data[data.columns[-1]]))
    data.drop(data.columns[-1], axis=1, inplace=True)

    num_columns = data.shape[1]

    fig, axes = plt.subplots(num_columns, 1, figsize=(10, 6 * num_columns))
    
    if num_columns == 1:
        axes = [axes]
    
    for i, ax in enumerate(axes):
        idx=0
        ax.scatter(np.asarray(data.index,dtype=np.int64)%rep_size, data[i], label=f'Column {i+1}')
        ax.set_title(f'Column {i+1}')
        ax.set_xlabel('ID Number')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.suptitle(f'Data from {os.path.basename(file_path)}')

    plt.savefig(file_path.replace('.txt', '.png'))
    plt.close()

def scan_and_plot(directory):
    txt_files = glob.glob(os.path.join(directory, '*.txt'))

    for file in txt_files:
        print(f'Processing {file}...')
        plot_data_from_file(file)
        print(f'Plot saved for {file}')
scan_and_plot('./')