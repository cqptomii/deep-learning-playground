from argparse import ArgumentParser

from src.experiments import DiffusionExperiment, VAEExperiment, GANExperiment

def main():
    parser = ArgumentParser(description="Launch the training / evaluation pipeline within the specified environment.")
    
    parser.add_argument("--data_path", type=str, help="Path to the dataset.")
    parser.add_argument("--output_path", default="./output", type=str, help="Path to save the output results.")
    parser.add_argument("--mode", default="diffusion", type=str, choices=["diffusion", "vae", "gan"], help="Specify the mode of operation: 'diffusion', 'vae', or 'gan'.")

    
    args = parser.parse_args()
    
    data_path = args.data_path
    output_path = args.output_path
    mode = args.mode
    
    if mode == "diffusion":
        experiment = DiffusionExperiment()
    elif mode == "vae":
        experiment = VAEExperiment()
    elif mode == "gan":
        experiment = GANExperiment()
    else:
        raise ValueError(f"Invalid mode: {mode}. Choose from 'diffusion', 'vae', or 'gan'.")
    
    ## Launch the experiment based on the selected mode
    experiment.launch_expirement()

if __name__ == "__main__":
    main()