import pandas as pd

def generate_recommendation(store_id: int, store_df: pd.DataFrame):
    
    cluster = store_df.loc[
        store_df['Store'] == store_id, 'Cluster'
    ].values[0]
    
    if cluster == 2:
        strategy = (
            "High-performance growth store. "
            "Recommend increasing inventory capacity, "
            "investing in promotions, and using this store as a benchmark."
        )
        
    elif cluster == 0:
        strategy = (
            "Holiday-sensitive store. "
            "Recommend optimizing seasonal campaigns "
            "and adjusting inventory before peak periods."
        )
        
    elif cluster == 1:
        strategy = (
            "Low-volume stable store. "
            "Recommend testing new marketing strategies "
            "and applying best practices from high-performing stores."
        )
        
    return {
        "store_id": int(store_id),
        "cluster": int(cluster),
        "recommendation": strategy
    }
