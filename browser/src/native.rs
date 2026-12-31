//! Native glue, the counterpart of `web.rs`: the engine fetches through `net::client::Client`
//! over direct TCP. Everything runs on one thread inside a tokio `LocalSet`, because the loader's
//! callbacks and the engine's queues are thread-local.

use crate::host::{self, Loader};
use crate::net::client::Client;
use crate::net::{FetchRequest, FetchResponse};
use std::future::Future;
use std::rc::Rc;
use url::Url;

pub struct NativeLoader {
    pub client: Rc<Client>,
}

impl Loader for NativeLoader {
    fn fetch(&self, req: FetchRequest, done: Box<dyn FnOnce(Result<FetchResponse, String>)>) {
        let client = self.client.clone();
        spawn_answered(async move { client.fetch(req).await }, done);
    }
    fn first_url(&self, req: &FetchRequest) -> Url {
        self.client.first_url(req)
    }
    fn script_cookies(&self, url: &Url) -> String {
        self.client.script_cookies(url)
    }
    fn set_script_cookie(&self, url: &Url, value: &str) {
        self.client.set_script_cookie(url, value);
    }
}

/// Run a request on this thread and always answer it: a request that panics fails, so the page's
/// counters drop and its navigation ends instead of waiting for ever.
fn spawn_answered(request: impl Future<Output = Result<FetchResponse, String>> + 'static, done: Box<dyn FnOnce(Result<FetchResponse, String>)>) {
    let task = tokio::task::spawn_local(request);
    tokio::task::spawn_local(async move { done(task.await.unwrap_or_else(|_| Err("The request failed".into()))) });
}

/// Use `client` for engines on this thread, and call `wake` whenever the engine has work.
pub fn install(client: Rc<Client>, wake: impl Fn() + 'static) {
    host::LOADER.with(|l| *l.borrow_mut() = Some(Rc::new(NativeLoader { client })));
    host::WAKER.with(|w| *w.borrow_mut() = Some(Box::new(wake)));
}

/// Whether the engine still has queued work or requests in flight.
pub fn busy() -> bool {
    host::TASKS.with(|t| !t.borrow().is_empty()) || host::NAVS.with(|n| !n.borrow().is_empty()) || host::PENDING_FETCHES.with(|p| p.get() > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::Mode;

    struct PanickingLoader;

    impl Loader for PanickingLoader {
        fn fetch(&self, _: FetchRequest, done: Box<dyn FnOnce(Result<FetchResponse, String>)>) {
            spawn_answered(async { panic!("a bug inside the request") }, done);
        }
        fn script_cookies(&self, _: &Url) -> String {
            String::new()
        }
        fn set_script_cookie(&self, _: &Url, _: &str) {}
    }

    #[test]
    fn a_request_that_panics_still_fails_and_releases_its_counter() {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            host::LOADER.with(|l| *l.borrow_mut() = Some(Rc::new(PanickingLoader)));
            let url = Url::parse("https://example.com/").unwrap();
            let result = Rc::new(std::cell::RefCell::new(None));
            let r = result.clone();
            host::start_fetch(FetchRequest::get(url, None, Mode::Navigate, "document"), move |res| {
                *r.borrow_mut() = Some(res.clone());
                host::Task::Navigation { nav: 0, result: res }
            });
            assert!(busy());
            for _ in 0..100 {
                if result.borrow().is_some() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            assert_eq!(result.borrow().as_ref().map(|r| r.as_ref().err().cloned()), Some(Some("The request failed".to_string())));
            assert_eq!(host::PENDING_FETCHES.with(|p| p.get()), 0);
            host::TASKS.with(|t| t.borrow_mut().clear());
            host::LOADER.with(|l| *l.borrow_mut() = None);
        });
    }
}
