use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{
        Dropout, DropoutConfig, Linear, LinearConfig, Relu,
        conv::{Conv2d, Conv2dConfig},
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig},
    },
    tensor::Device,
};

#[derive(Config, Debug)]
pub struct ModelConfig {
    num_classes: usize,
    hidden_size: usize,
    dropout: f64,
}

impl ModelConfig {
    pub fn init(&self, device: &Device) -> Model {
        Model {
            conv1: Conv2dConfig::new([1, 8], [3, 3]).init(device),
            dropout1: DropoutConfig::new(self.dropout).init(),
            conv2: Conv2dConfig::new([8, 16], [3, 3]).init(device),
            dropout2: DropoutConfig::new(self.dropout).init(),
            activation2: Relu::new(),
            pool2: AdaptiveAvgPool2dConfig::new([8, 8]).init(),
            linear3: LinearConfig::new(16 * 8 * 8, self.hidden_size).init(device),
            dropout3: DropoutConfig::new(self.dropout).init(),
            activation3: Relu::new(),
            linear4: LinearConfig::new(self.hidden_size, self.num_classes).init(device),
        }
    }
}

#[derive(Module, Debug)]
pub struct Model {
    conv1: Conv2d,
    dropout1: Dropout,
    conv2: Conv2d,
    dropout2: Dropout,
    activation2: Relu,
    pool2: AdaptiveAvgPool2d,
    linear3: Linear,
    dropout3: Dropout,
    activation3: Relu,
    linear4: Linear,
}

impl Model {
    pub fn forward(&self, x: Tensor<3>) -> Tensor<2> {
        let [batch_size, height, width] = x.dims();

        let x = x.reshape([batch_size, 1, height, width]);

        let x = self.conv1.forward(x);
        let x = self.dropout1.forward(x);

        let x = self.conv2.forward(x);
        let x = self.dropout2.forward(x);
        let x = self.activation2.forward(x);

        let x = self.pool2.forward(x);
        let x = x.reshape([batch_size, 16 * 8 * 8]);

        let x = self.linear3.forward(x);
        let x = self.dropout3.forward(x);
        let x = self.activation3.forward(x);

        self.linear4.forward(x)
    }
}
