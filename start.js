module.exports = {
  daemon: true,
  run: [
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "edit-runtime",
        message: ['"{{platform === \'win32\' ? \'env/Scripts/python.exe\' : \'env/bin/python\'}}" ../backend/server.py --port {{port}}'],
        on: [{
          // The regular expression pattern to monitor.
          // When this pattern occurs in the shell terminal, the shell will return,
          // and the script will go onto the next step.
          event: "/(http:\\/\\/[0-9.:]+)/",

          // "done": true will move to the next step while keeping the shell alive.
          done: true
        }]
      }
    },
    {
      // Remember where the backend is listening so the chat server can reach it
      method: "local.set",
      params: {
        backend_url: "{{input.event[1]}}"
      }
    },
    // 2. Start the chat web app, pointed at the backend
    {
      method: "shell.run",
      params: {
        env: {
          PORT: "{{port}}",
          BACKEND_URL: "{{local.backend_url}}"
        },
        path: "app",
        message: [
          "node server.mjs"
        ],
        on: [{
          // The regular expression pattern to monitor.
          // When this pattern occurs in the shell terminal, the shell will return,
          // and the script will go onto the next step.
          event: "/(http:\\/\\/[0-9.:]+)/",

          // "done": true will move to the next step while keeping the shell alive.
          done: true
        }]
      }
    },
    {
      // This step sets the local variable 'url'.
      // This local variable will be used in pinokio.js to display the "Open Web UI" tab when the value is set.
      method: "local.set",
      params: {
        // the input.event is the regular expression match object from the previous step
        url: "{{input.event[1]}}"
      }
    }
  ]
}
