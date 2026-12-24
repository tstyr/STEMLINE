//! Minimal ONNX model writer.  Networks are described in Rust and handed to ONNX Runtime
//! in memory, so no converted weights and no Python exporter are needed.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Type {
    F32 = 1,
    I32 = 6,
    I64 = 7,
    Bool = 9,
    F16 = 10,
}

pub enum Attr<'a> {
    Int(i64),
    Float(f32),
    Ints(&'a [i64]),
    Str(&'a str),
}

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}
fn number(out: &mut Vec<u8>, field: u64, value: i64) {
    varint(out, field << 3);
    varint(out, value as u64);
}
fn bytes(out: &mut Vec<u8>, field: u64, value: &[u8]) {
    varint(out, field << 3 | 2);
    varint(out, value.len() as u64);
    out.extend_from_slice(value);
}

/// A dimension is a fixed size, or a named free size.
#[derive(Clone, Copy)]
pub enum Dim<'a> {
    Is(usize),
    Any(&'a str),
}

#[derive(Default)]
pub struct Graph {
    nodes: Vec<u8>,
    initializers: Vec<u8>,
    inputs: Vec<u8>,
    outputs: Vec<u8>,
    count: usize,
}

impl Graph {
    fn fresh(&mut self) -> String {
        self.count += 1;
        format!("t{}", self.count)
    }

    pub fn node(&mut self, domain: &str, op: &str, inputs: &[&str], outputs: &[&str], attributes: &[(&str, Attr)]) {
        let mut node = Vec::new();
        inputs.iter().for_each(|name| bytes(&mut node, 1, name.as_bytes()));
        outputs.iter().for_each(|name| bytes(&mut node, 2, name.as_bytes()));
        bytes(&mut node, 3, format!("{op}_{}", outputs[0]).as_bytes());
        bytes(&mut node, 4, op.as_bytes());
        for (name, value) in attributes {
            let mut attribute = Vec::new();
            bytes(&mut attribute, 1, name.as_bytes());
            let kind = match value {
                Attr::Float(v) => {
                    varint(&mut attribute, 2 << 3 | 5);
                    attribute.extend_from_slice(&v.to_le_bytes());
                    1
                }
                Attr::Int(v) => {
                    number(&mut attribute, 3, *v);
                    2
                }
                Attr::Str(v) => {
                    bytes(&mut attribute, 4, v.as_bytes());
                    3
                }
                Attr::Ints(v) => {
                    v.iter().for_each(|v| number(&mut attribute, 8, *v));
                    7
                }
            };
            number(&mut attribute, 20, kind);
            bytes(&mut node, 5, &attribute);
        }
        if !domain.is_empty() {
            bytes(&mut node, 7, domain.as_bytes());
        }
        bytes(&mut self.nodes, 1, &node);
    }

    /// Append a node with one output and return that output's name.  Operators of the
    /// `com.microsoft` domain are written as `com.microsoft::Name`.
    pub fn op(&mut self, op: &str, inputs: &[&str], attributes: &[(&str, Attr)]) -> String {
        let output = self.fresh();
        let (domain, op) = op.split_once("::").unwrap_or(("", op));
        self.node(domain, op, inputs, &[&output], attributes);
        output
    }

    pub fn split(&mut self, input: &str, axis: i64, parts: usize) -> Vec<String> {
        let outputs: Vec<String> = (0..parts).map(|_| self.fresh()).collect();
        let names: Vec<&str> = outputs.iter().map(String::as_str).collect();
        self.node("", "Split", &[input], &names, &[("axis", Attr::Int(axis)), ("num_outputs", Attr::Int(parts as i64))]);
        outputs
    }

    pub fn constant(&mut self, kind: Type, shape: &[usize], raw: &[u8]) -> String {
        let name = self.fresh();
        let mut tensor = Vec::with_capacity(raw.len() + 64);
        shape.iter().for_each(|size| number(&mut tensor, 1, *size as i64));
        number(&mut tensor, 2, kind as i64);
        bytes(&mut tensor, 8, name.as_bytes());
        bytes(&mut tensor, 9, raw);
        bytes(&mut self.initializers, 5, &tensor);
        name
    }
    pub fn floats(&mut self, shape: &[usize], data: &[f32]) -> String {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        self.constant(Type::F32, shape, bytemuck::cast_slice(data))
    }
    pub fn ints(&mut self, data: &[i64]) -> String {
        self.constant(Type::I64, &[data.len()], bytemuck::cast_slice(data))
    }

    fn value(name: &str, kind: Type, shape: &[Dim]) -> Vec<u8> {
        let mut dims = Vec::new();
        for dim in shape {
            let mut one = Vec::new();
            match dim {
                Dim::Is(size) => number(&mut one, 1, *size as i64),
                Dim::Any(name) => bytes(&mut one, 2, name.as_bytes()),
            }
            bytes(&mut dims, 1, &one);
        }
        let (mut tensor, mut wrapped, mut info) = (Vec::new(), Vec::new(), Vec::new());
        number(&mut tensor, 1, kind as i64);
        bytes(&mut tensor, 2, &dims);
        bytes(&mut wrapped, 1, &tensor);
        bytes(&mut info, 1, name.as_bytes());
        bytes(&mut info, 2, &wrapped);
        info
    }
    pub fn input(&mut self, name: &str, kind: Type, shape: &[Dim]) {
        bytes(&mut self.inputs, 11, &Self::value(name, kind, shape));
    }
    pub fn output(&mut self, from: &str, name: &str, kind: Type, shape: &[Dim]) {
        if from != name {
            self.node("", "Identity", &[from], &[name], &[]);
        }
        bytes(&mut self.outputs, 12, &Self::value(name, kind, shape));
    }

    pub fn finish(self) -> Vec<u8> {
        let mut graph = self.nodes;
        bytes(&mut graph, 2, b"stemline");
        graph.extend_from_slice(&self.initializers);
        graph.extend_from_slice(&self.inputs);
        graph.extend_from_slice(&self.outputs);
        let mut model = Vec::with_capacity(graph.len() + 64);
        number(&mut model, 1, 9);
        for (domain, version) in [("", 20), ("com.microsoft", 1)] {
            let mut set = Vec::new();
            bytes(&mut set, 1, domain.as_bytes());
            number(&mut set, 2, version);
            bytes(&mut model, 8, &set);
        }
        bytes(&mut model, 7, &graph);
        model
    }
}
