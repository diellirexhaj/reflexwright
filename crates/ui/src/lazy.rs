//! Results that are calculated in the background, whenever what they depend on has changed.

use std::sync::mpsc::{Receiver, TryRecvError, channel};

pub struct Lazy<K, T> {
    key: Option<K>,
    value: Option<T>,
    pending: Option<Receiver<T>>,
}

impl<K, T> Default for Lazy<K, T> {
    fn default() -> Self {
        Self { key: None, value: None, pending: None }
    }
}

impl<K: PartialEq, T: Send + 'static> Lazy<K, T> {
    /// The newest result. It may belong to an older key while the new one is being calculated.
    pub fn get(&mut self, key: K, ctx: &egui::Context, make: impl FnOnce() -> T + Send + 'static) -> Option<&T> {
        self.collect();
        if self.key.as_ref() != Some(&key) && self.pending.is_none() {
            let (send, receive) = channel();
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                let _ = send.send(make());
                ctx.request_repaint();
            });
            self.key = Some(key);
            self.pending = Some(receive);
        }
        self.value.as_ref()
    }

    fn collect(&mut self) {
        if let Some(pending) = &self.pending {
            match pending.try_recv() {
                Ok(v) => {
                    self.value = Some(v);
                    self.pending = None;
                }
                Err(TryRecvError::Disconnected) => self.pending = None,
                Err(TryRecvError::Empty) => {}
            }
        }
    }

    pub fn busy(&self) -> bool {
        self.pending.is_some()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}
