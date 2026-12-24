//! Graph renders never need the shared pool. The test blocks every worker of the process's pool at once, so it has a
//! program of its own.

use std::sync::{Arc, Barrier, mpsc};
use std::time::Duration;

use texturecraft_compose::graphs::RenderEnv;
use texturecraft_compose::{BakedMaps, GraphStore, ImageRes, ImageStore};
use texturecraft_core::{GraphInput, GraphRef, text_key};

const COLOUR: &str = "format 3\nsize 16\nnode 1 color r=0.25 g=0.5 b=0.75\noutput colour 1\n";
const INVERT: &str = "format 3\nsize 16\nnode 1 input idx=0\nnode 2 invert in=@1\noutput out 2\n";
/// Large enough that sampling an input splits into pieces.
const SIDE: usize = 256;
const HANG: Duration = Duration::from_secs(20);

/// As when a brush's stamps render side by side: every worker waits for a render of its own, so a piece of a render
/// handed to the workers' pool would never run.
#[test]
fn renders_finish_while_every_worker_of_the_shared_pool_waits_for_one() {
    let (done, finished) = mpsc::channel();
    // a watchdog: the test fails instead of hanging
    std::thread::spawn(move || {
        let mut nested = GraphRef::new(text_key(INVERT), "invert");
        nested.inputs.insert(0, GraphInput::Nested(Box::new(GraphRef::new(text_key(COLOUR), "colour"))));
        let mut image = GraphRef::new(text_key(INVERT), "invert");
        image.inputs.insert(0, GraphInput::Image("picture".into()));
        let mut images = ImageStore::default();
        images.insert("picture".into(), Arc::new(ImageRes::new(2, 2, vec![[0.5; 4]; 4], false)));
        let baked = BakedMaps::default();

        for graph in [nested, image] {
            let all_in = Barrier::new(rayon::current_num_threads());
            let rendered = rayon::broadcast(|_| {
                let mut store = GraphStore::default();
                store.add_text(COLOUR);
                store.add_text(INVERT);
                all_in.wait();
                store.cook(&graph, &RenderEnv { baked: &baked, images: &images, size: [SIDE; 2], signed: false }, &[]).is_ok()
            });
            assert!(rendered.into_iter().all(|ok| ok));
        }
        let _ = done.send(());
    });
    finished.recv_timeout(HANG).expect("a render waited for the pool whose workers wait for renders");
}
