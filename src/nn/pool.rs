//! Tensors in the memory of a device, for graphs that share weights and caches.
use super::{Device, Options, onnx::{Dim, Graph, Type}, session};
use anyhow::Result;
use half::{f16, slice::HalfFloatSliceExt};
use ort::{memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType}, session::Session, value::{DynTensor, Tensor, TensorElementType}};
use rayon::prelude::*;

pub type Named = Vec<(String, DynTensor)>;

pub struct Pool {
    device: Device,
    allocator: Allocator,
    /// Identity graphs by type and rank.  Copying through a graph is the supported way into
    /// DirectML memory.  They also own the allocator's device, so they are dropped last.
    copies: Vec<((Type, usize), Session)>,
}

fn copy(kind: Type, rank: usize, device: &Device) -> Result<Session> {
    let mut g = Graph::default();
    let shape: Vec<Dim> = ["a", "b", "c", "d"][..rank].iter().map(|n| Dim::Any(n)).collect();
    g.input("x", kind, &shape);
    g.output("x", "y", kind, &shape);
    session(&g.finish(), device, &Options::default())
}

impl Pool {
    pub fn new(device: &Device) -> Result<Self> {
        let first = copy(Type::F32, 1, device)?;
        let allocator = match device {
            Device::Gpu(_) => Allocator::new(&first, MemoryInfo::new(AllocationDevice::DIRECTML, 0, AllocatorType::Device, MemoryType::Default)?)?,
            Device::Cpu => Allocator::default(),
        };
        Ok(Self { device: device.clone(), allocator, copies: vec![((Type::F32, 1), first)] })
    }

    /// A tensor with arbitrary contents.
    pub fn empty(&self, half: bool, shape: &[usize]) -> Result<DynTensor> {
        Ok(DynTensor::new(&self.allocator, if half { TensorElementType::Float16 } else { TensorElementType::Float32 }, shape.to_vec())?)
    }

    pub fn zeros(&mut self, half: bool, shape: &[usize]) -> Result<DynTensor> {
        if self.device.is_gpu() {
            return self.upload(half, shape, &vec![0.; shape.iter().product()]);
        }
        // Graphs can only write into memory of the allocator.
        let mut value = self.empty(half, shape)?;
        if half {
            value.try_extract_tensor_mut::<f16>()?.1.fill(f16::ZERO);
        } else {
            value.try_extract_tensor_mut::<f32>()?.1.fill(0.);
        }
        Ok(value)
    }

    pub fn upload(&mut self, half: bool, shape: &[usize], data: &[f32]) -> Result<DynTensor> {
        self.place(half, tensor(half, shape, data)?, shape)
    }
    pub fn place(&mut self, half: bool, value: DynTensor, shape: &[usize]) -> Result<DynTensor> {
        if !self.device.is_gpu() {
            return Ok(value);
        }
        let key = (if half { Type::F16 } else { Type::F32 }, shape.len());
        let at = match self.copies.iter().position(|(k, _)| *k == key) {
            Some(at) => at,
            None => {
                self.copies.push((key, copy(key.0, key.1, &self.device)?));
                self.copies.len() - 1
            }
        };
        let mut target = self.empty(half, shape)?;
        let session = &mut self.copies[at].1;
        let mut binding = session.create_binding()?;
        binding.bind_input("x", &value)?;
        binding.bind_output("y", &mut target)?;
        session.run_binding(&binding)?;
        // Other sessions do not wait for this one.
        binding.synchronize_outputs()?;
        Ok(target)
    }
}

/// Values in main memory, in single or half precision.
pub fn tensor(half: bool, shape: &[usize], data: &[f32]) -> Result<DynTensor> {
    Ok(if half {
        let mut values = vec![f16::ZERO; data.len()];
        values.par_chunks_mut(1 << 16).zip(data.par_chunks(1 << 16)).for_each(|(to, from)| to.convert_from_f32_slice(from));
        Tensor::from_array((shape.to_vec(), values))?.upcast()
    } else {
        Tensor::from_array((shape.to_vec(), data.to_vec()))?.upcast()
    })
}
