use burn::{data::dataset::Dataset, optim::AdamConfig, tensor::Device};

use crate::{model::ModelConfig, training::TrainingConfig};

mod data;
mod inference;
mod model;
mod training;

fn main() {
    let device = Device::wgpu(Default::default());

    let artifact_dir = "artifacts";
    crate::training::train(
        artifact_dir,
        TrainingConfig::new(
            ModelConfig::new(10, 512, 0.25),
            AdamConfig::new(),
            10,
            64,
            4,
            42,
            1e-4,
        ),
        device.clone(),
    );

    crate::inference::infer(
        artifact_dir,
        device.clone(),
        burn::data::dataset::vision::MnistDataset::test()
            .get(42)
            .unwrap(),
    );
}
