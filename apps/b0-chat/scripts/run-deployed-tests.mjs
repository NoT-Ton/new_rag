import {spawn} from 'node:child_process';
// Explicit live command: sends retrieved textbook evidence to OpenRouter/Nebius
// and creates one isolated test session/room in the configured app database.
const child=spawn(process.execPath,['node_modules/vitest/vitest.mjs','run','tests/deployed.live.test.ts'],{
  stdio:'inherit',windowsHide:true,env:{...process.env,B0_DEPLOYED_LIVE_TESTS:'1'},
});
child.on('exit',code=>{process.exitCode=code??1;});
