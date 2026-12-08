from datetime import date
import sys
import pandas as pd
import os
import re
import pyarrow

# Get the directory of the current script
current_script_path = os.path.dirname(os.path.abspath(__file__))
dir_executables = os.path.join(current_script_path, 'Executables')

sys.path.insert(0, dir_executables)
import local_dataset_creator_0

dir_futures = os.path.join(current_script_path, 'Experimental_Platform', 'Futures')
sys.path.insert(0, dir_futures)
import local_dataset_creator_f

'Define control parameters:'
if __name__ == '__main__':
    run_for_first_time = True
    
    if run_for_first_time == True:
        local_dataset_creator_0.execute_local_dataset_creator_0_outputs(dir_executables)
        local_dataset_creator_f.execute_local_dataset_creator_f_outputs(dir_futures)
        local_dataset_creator_0.execute_local_dataset_creator_0_inputs(dir_executables)
        local_dataset_creator_f.execute_local_dataset_creator_f_inputs(dir_futures)
    
    ############################################################################################################
    output_dataset_0_path = os.path.join(dir_executables, 'output_dataset_0.csv')
    df_0_output = pd.read_csv(output_dataset_0_path, index_col=None, header=0, low_memory=False)
    df_0_output['Scen_fut'] = df_0_output['Strategy'].astype(str) + "_" + df_0_output['Future.ID'].astype(str)
    
    # output_dataset_f_path = os.path.join(dir_futures, 'output_dataset_f.csv')
    output_dataset_f_path = os.path.join(dir_futures, 'output_dataset_f.parquet')
    # df_f_output = pd.read_csv( output_dataset_f_path, index_col=None, header=0)
    df_f_output = pd.read_parquet(output_dataset_f_path, engine='pyarrow')

    # Reemplazar valores no finitos (NaN, inf, -inf) con un valor predeterminado
    df_0_output['YEAR'] = pd.to_numeric(df_0_output['YEAR'], errors='coerce')  # Convierte valores no válidos a NaN
    df_0_output['YEAR'] = df_0_output['YEAR'].fillna(0)  # Rellena NaN con 0 (puedes usar otro valor si prefieres)
    df_0_output['YEAR'] = df_0_output['YEAR'].astype(int)  # Convierte a int
    
    df_f_output['YEAR'] = pd.to_numeric(df_f_output['YEAR'], errors='coerce')  # Convierte valores no válidos a NaN
    df_f_output['YEAR'] = df_f_output['YEAR'].fillna(0)  # Rellena NaN con 0 (puedes usar otro valor si prefieres)
    df_f_output['YEAR'] = df_f_output['YEAR'].astype(int)  # Convierte a int


    # df_0_output['YEAR'] = df_0_output['YEAR'].astype(int)
    # df_f_output['YEAR'] = df_f_output['YEAR'].astype(int)
    li_output = [df_0_output, df_f_output]
    #
    df_output = pd.concat(li_output, axis=0, ignore_index=True)
    df_output.sort_values(by=[
        'Strategy', 'Future.ID', 'REGION', 'COMMODITY', 'TECHNOLOGY', 'EMISSION',
        'YEAR', 'TIMESLICE', 'MODE_OF_OPERATION', 'SEASON', 'DAYTYPE',
        'DAILYTIMEBRACKET', 'STORAGE', 'STORAGEINTRADAY', 'STORAGEINTRAYEAR', 'UDC'
    ], inplace=True)
    
    ############################################################################################################
    input_dataset_0_path = os.path.join(dir_executables, 'input_dataset_0.csv')
    df_0_input = pd.read_csv(input_dataset_0_path, index_col=None, header=0, low_memory=False)
    df_0_input['Scen_fut'] = df_0_input['Strategy'].astype(str) + "_" + df_0_input['Future.ID'].astype(str)
    
    # input_dataset_f_path = os.path.join(dir_futures, 'input_dataset_f.csv')
    input_dataset_f_path = os.path.join(dir_futures, 'input_dataset_f.parquet')
    # df_f_input = pd.read_csv(input_dataset_f_path, index_col=None, header=0, low_memory=False)
    df_f_input = pd.read_parquet(input_dataset_f_path, engine='pyarrow')
    li_intput = [df_0_input, df_f_input]
    #
    df_input = pd.concat(li_intput, axis=0, ignore_index=True)
    df_input.sort_values(by=[
        'Strategy', 'Future.ID', 'REGION', 'COMMODITY', 'TECHNOLOGY', 'EMISSION',
        'YEAR', 'TIMESLICE', 'MODE_OF_OPERATION', 'SEASON', 'DAYTYPE',
        'DAILYTIMEBRACKET', 'STORAGE', 'STORAGEINTRADAY', 'STORAGEINTRAYEAR', 'UDC'
    ], inplace=True)

    # Reemplazar valores no finitos (NaN, inf, -inf) con un valor predeterminado
    df_output['YEAR'] = pd.to_numeric(df_output['YEAR'], errors='coerce')  # Convierte valores no válidos a NaN
    df_output['YEAR'] = df_output['YEAR'].fillna(0)  # Rellena NaN con 0 (puedes usar otro valor si prefieres)
    df_output['YEAR'] = df_output['YEAR'].astype(int)  # Convierte a int
    
    df_input['YEAR'] = pd.to_numeric(df_input['YEAR'], errors='coerce')  # Convierte valores no válidos a NaN
    df_input['YEAR'] = df_input['YEAR'].fillna(0)  # Rellena NaN con 0 (puedes usar otro valor si prefieres)
    df_input['YEAR'] = df_input['YEAR'].astype(int)  # Convierte a int

    
    # df_output['YEAR'] = df_output['YEAR'].astype(int)
    # df_input['YEAR'] = df_input['YEAR'].astype(int)
    dfa_list = [ df_output, df_input ]
    
    today = date.today()
    
    import glob

    def parse_cplex_objective_value(file_path):
        with open(file_path, 'r') as file:
            inside_header = False
            header_lines = []
    
            for line in file:
                stripped = line.strip()
    
                if stripped.startswith("<header"):
                    inside_header = True
    
                if inside_header:
                    header_lines.append(stripped)
    
                if inside_header and stripped.endswith("/>"):
                    header_text = " ".join(header_lines)
                    match = re.search(r'objectiveValue="([^"]+)"', header_text)
                    if match:
                        return float(match.group(1))
                    return None
        return None
    
    
    def collect_total_system_costs(dir_executables, dir_futures):
        rows = []
    
        # Base futures (future 0)
        for sol_file in glob.glob(os.path.join(dir_executables, '*', '*_Output.sol')):
            filename = os.path.basename(sol_file)
            folder = os.path.basename(os.path.dirname(sol_file))
    
            # Example: folder = Scenario1_0
            if folder.endswith('_0'):
                strategy = folder[:-2]
                future_id = 0
            else:
                strategy = folder
                future_id = None
    
            objective_value = parse_cplex_objective_value(sol_file)
            if objective_value is not None:
                rows.append({
                    'Strategy': strategy,
                    'Future.ID': future_id,
                    'TotalSystemCost': objective_value
                })
    
        # RDM futures
        for sol_file in glob.glob(os.path.join(dir_futures, '*', '*', '*_Output.sol')):
            filename = os.path.basename(sol_file)
            scenario_folder = os.path.basename(os.path.dirname(os.path.dirname(sol_file)))
            future_folder = os.path.basename(os.path.dirname(sol_file))
    
            strategy = scenario_folder
    
            # Assumes future folder name is the future id; adjust if needed
            future_id = int(future_folder.split('_')[-1])
    
            objective_value = parse_cplex_objective_value(sol_file)
            if objective_value is not None:
                rows.append({
                    'Strategy': strategy,
                    'Future.ID': future_id,
                    'TotalSystemCost': objective_value
                })
    
        df_costs = pd.DataFrame(rows)
        df_costs = df_costs.drop_duplicates(subset=['Strategy', 'Future.ID'], keep='last')
        df_costs = df_costs.sort_values(['Strategy', 'Future.ID'])

        return df_costs
    #
    # Check if 'Results' folder exists, and create it if not
    if not os.path.exists('Results'):
        os.makedirs('Results')
        print("Folder 'Results' created.")
    else:
        print("Folder 'Results' already exists.")
    #
    df_output = dfa_list[0]
    output_path = os.path.join('Results','OSEMOSYS_Energy_Output.csv')
    df_output.to_csv ( output_path, index = None, header=True)
    # Also write under 1_Experiment/Results for convenience
    # exp_results_dir = os.path.join('workflow','1_Experiment','Results')
    # if not os.path.exists(exp_results_dir):
    #     os.makedirs(exp_results_dir)
    # df_output.to_csv(os.path.join(exp_results_dir,'OSEMOSYS_Energy_Output.csv'), index=None, header=True)
    #
    df_input = dfa_list[1]
    input_path = os.path.join('Results','OSEMOSYS_Energy_Input.csv')
    df_input.to_csv ( input_path, index = None, header=True)
    # Mirror input under 1_Experiment/Results as well
    # df_input.to_csv(os.path.join(exp_results_dir,'OSEMOSYS_Energy_Input.csv'), index=None, header=True)
    
    df_costs = collect_total_system_costs(dir_executables, dir_futures)
    df_costs.to_csv(os.path.join('Results', 'OSEMOSYS_Total_System_Cost.csv'), index=False)
    #df_costs.to_csv(os.path.join(exp_results_dir, 'OSEMOSYS_Total_System_Cost.csv'), index=False)
    
    # Clean intermediate files
    
    def cleanup_intermediate_files(dir_executables, dir_futures):
        import os
    
        deleted_files = 0
    
        # Clean base futures (Executables)
        for root, dirs, files in os.walk(dir_executables):
            for file in files:
                if file.endswith('_Input.csv') or file.endswith('_Output.sol'):
                    file_path = os.path.join(root, file)
                    try:
                        os.remove(file_path)
                        deleted_files += 1
                    except Exception as e:
                        print(f"Could not delete {file_path}: {e}")
    
        # Clean RDM futures
        for root, dirs, files in os.walk(dir_futures):
            for file in files:
                if file.endswith('_Input.csv') or file.endswith('_Output.sol'):
                    file_path = os.path.join(root, file)
                    try:
                        os.remove(file_path)
                        deleted_files += 1
                    except Exception as e:
                        print(f"Could not delete {file_path}: {e}")
    
        print(f"Cleanup completed. Deleted {deleted_files} files.")
    
    # Run cleanup AFTER writing final results
    cleanup_intermediate_files(dir_executables, dir_futures)
