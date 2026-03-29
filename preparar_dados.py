import numpy as np
import pandas as pd
import datetime as dt
# from scipy.integrate import trapz

INPUT_CSV = "#1.csv"
OUTPUT_CSV = "dataset_cliente1.csv"

def real_capacity_cal(time_data, current, SOC_data):
    if np.sum(np.isnan(current)) > len(current) * 0.1:
        return 0
    current = current.ffill()

    time_sec = (time_data - time_data.iloc[0]).dt.total_seconds()

    accumulated_Q = np.trapz(current, time_sec) / 3600 * (-1)

    delta_SOC = SOC_data.iloc[-1] - SOC_data.iloc[0]
    if delta_SOC <= 0:
        return 0

    label_Ca = accumulated_Q / delta_SOC * 100
    return abs(label_Ca)

def process_vehicle_data(csv_path):
    print(f"--- Processando {csv_path} ---")

    try:
        df = pd.read_csv(csv_path)
        print("Arquivo carregado com sucesso.")
    except Exception as e:
        print(f"ERRO CRÍTICO ao abrir arquivo: {e}")
        return None

    expected_cols = ['number','record_time','soc','pack_voltage','charge_current',
                     'max_cell_voltage','min_cell_voltage','max_temperature',
                     'min_temperature','available_energy','available_capacity']

    if len(df.columns) == len(expected_cols):
        df.columns = expected_cols
    else:
        print(f"AVISO: Número de colunas diferente ({len(df.columns)}). Tentando usar as primeiras {len(expected_cols)}.")
        df = df.iloc[:, :len(expected_cols)]
        df.columns = expected_cols

    df['record_time'] = pd.to_datetime(df['record_time'], format='%Y%m%d%H%M%S', errors='coerce')

    df = df.dropna(subset=['record_time'])
    df = df.sort_values(by='record_time').reset_index(drop=True)

    time_diff = df['record_time'].diff()
    cycle_breaks = time_diff > dt.timedelta(seconds=60)
    cycle_ids = cycle_breaks.cumsum()

    print(f"Total de segmentos detectados: {cycle_ids.max() + 1}")

    processed_cycles = []

    for cycle_id, cycle_data in df.groupby(cycle_ids):
        cycle_data = cycle_data.reset_index(drop=True)

        if len(cycle_data) < 10: continue

        delta_soc = cycle_data['soc'].iloc[-1] - cycle_data['soc'].iloc[0]
        if delta_soc < 5: continue

        capacity = real_capacity_cal(cycle_data['record_time'], cycle_data['charge_current'], cycle_data['soc'])

        if capacity < 0.1 or capacity > 400: continue

        processed_cycles.append({
            'Voltage': cycle_data['pack_voltage'].mean(),
            'Current': cycle_data['charge_current'].mean(),
            'Temperature': cycle_data['max_temperature'].mean(),
            'SOH_Ah': capacity
        })

    if not processed_cycles:
        print("ERRO: Nenhum ciclo passou nos filtros. Verifique se os dados de SOC/Corrente estão zerados.")
        return None

    result_df = pd.DataFrame(processed_cycles)
    print(f"Ciclos válidos extraídos: {len(result_df)}")

    initial_capacity = result_df['SOH_Ah'].iloc[0]
    result_df['SOH'] = (result_df['SOH_Ah'] / initial_capacity) * 100

    result_df['SOH'] = result_df['SOH'].rolling(window=15, center=True, min_periods=1).median()

    result_df['SOH'] = result_df['SOH'].bfill().ffill()

    return result_df

if __name__ == "__main__":
    df_final = process_vehicle_data(INPUT_CSV)

    if df_final is not None:
        cols = ['Voltage', 'Current', 'Temperature', 'SOH']
        df_final[cols].to_csv(OUTPUT_CSV, index=False)
        print("\n--- SUCESSO ---")
        print(df_final.head())
        print(f"Arquivo salvo: {OUTPUT_CSV}")
    else:
        print("\n--- FALHA ---")
