def save_csv(
        dataframe,
        output_path
):

    dataframe.to_csv(
        output_path,
        index=False
    )