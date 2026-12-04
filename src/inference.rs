use burn::{
    config::Config,
    data::{dataloader::batcher::Batcher, dataset::vision::MnistItem},
    module::Module,
    store::ModuleRecord,
    tensor::Device,
};

use crate::{data::MnistBatcher, model::ModelConfig};

pub fn infer(artifact_dir: &str, device: impl Into<Device>, item: MnistItem) {
    let device = device.into();
    let config = ModelConfig::load(format!("{artifact_dir}/model_config.json"))
        .expect("Model config should exist; run train first");
    let record = ModuleRecord::load(format!("{artifact_dir}/model"))
        .expect("Trained model should exist; run train first");

    let model = config.init(&device).load_record(record);

    let label = item.label;
    let batch = MnistBatcher::default().batch(vec![item], &device);
    let output = model.forward(batch.features);
    let predicted = output.argmax(1).flatten::<1>(0, 1).into_scalar::<u8>();

    println!("Predicted {predicted} Expected {label}");
}
