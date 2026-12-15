# Load necessary modules 
module load conda

# Activate your conda environment 
conda activate mace-defect

nvidia-smi

# Print job information
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader,nounits)"

# Run MACE training
echo "Starting MACE training..."
mace_run_train --config ./config/scratch_config.yaml

# Check exit status
if [ $? -eq 0 ]; then
    echo "MACE training completed successfully!"
else
    echo "MACE training failed with exit code $?"
fi

echo "End Time: $(date)"
