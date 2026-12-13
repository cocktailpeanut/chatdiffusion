module.exports = {
  run: [{
    method: "script.stop",
    params: {
      uri: "start.js"
    }
  }, {
    method: "shell.run",
    params: {
      message: "git pull"
    }
  }, {
    method: "script.start",
    params: { uri: "install.js" }
  }]
}
