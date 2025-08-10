# Teeth Similarity API

## Prerequisite

Make sure poetry is installed

```sh
sudo apt install python3-poetry
```

Make sure the scripts are executable

```sh
chmod +x scripts/run.sh
chmod +x scripts/run_dev.sh
```

## Run the program

If hot reloading is not required

```sh
./scripts/run.sh
```

If hot reloading is required, for development purpose

```sh
./scripts/run_dev.sh
```

## Example usage

Access through : http://127.0.0.1:8001/docs

Request inference

![post request](assets/choose_teeth.png)
![post request](assets/most_similar_crown.png)


Here are all the results of .ipynb files, it can be viewed from this link. Download the HTML file and open it with chosen browser:
https://drive.google.com/drive/folders/1KYy1JN0NvM1VAQLI2_TeBQcXdqP1Aj0Q