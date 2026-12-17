from ucimlrepo import fetch_ucirepo

def get_data(data_name, **kwargs):
    if data_name == 'default':
        return default(**kwargs)
    else:
        raise ValueError('dataset is not support')

def default(**kwargs):
    # fetch dataset 
    default_of_credit_card_clients = fetch_ucirepo(id=350) 
    
    # data (as pandas dataframes) 
    X = default_of_credit_card_clients.data.features 
    y = default_of_credit_card_clients.data.targets 

    cols = default_of_credit_card_clients.variables
    X.columns = cols[cols["name"].isin(X.columns)]["description"].to_list()
    y.columns = ['Label']
    
    return X, y


if __name__ == "__main__":
    default()
