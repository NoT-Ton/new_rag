import { spawn } from 'node:child_process';
const child=spawn(process.execPath,['node_modules/vitest/vitest.mjs','run','tests/openrouter.live.test.ts'],{
  stdio:'inherit',windowsHide:true,env:{...process.env,B0_LIVE_TESTS:'1'},
});
child.on('exit',code=>{process.exitCode=code ?? 1;});
