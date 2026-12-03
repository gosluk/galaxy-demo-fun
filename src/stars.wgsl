struct Params { time: f32, tilt: f32, width: f32, height: f32 };
struct Star { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> stars: array<Star>;
struct Particle { position: vec4<f32>, velocity: vec4<f32> };
@group(0) @binding(2) var<storage, read> particles: array<Particle>;
struct VertexOut { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) color: vec3<f32> };
@vertex fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOut {
    var corners = array<vec2<f32>, 6>(vec2(-1.,-1.), vec2(1.,-1.), vec2(-1.,1.), vec2(-1.,1.), vec2(1.,-1.), vec2(1.,1.));
    let s = stars[instance];
    var screen: vec2<f32>;
    var brightness: f32;
    var tint: vec3<f32>;
    var size: f32;
    if s.a.x < 0.0 {
        screen = vec2(s.a.y * p.width, s.a.z * p.height);
        brightness = s.a.w;
        tint = vec3(120.,150.,220.);
        size = 1.5;
    } else {
        let t = p.time;
        let particle = particles[instance];
        if particle.position.w == 0.0 {
            var hidden: VertexOut;
            hidden.position = vec4(2.0, 2.0, 0.0, 1.0);
            hidden.uv = vec2(0.0);
            hidden.color = vec3(0.0);
            return hidden;
        }
        var x = particle.position.x;
        var y = particle.position.y;
        let clouds = (sin(x*8.0+1.2)*cos(y*9.0-0.4) + 0.55*sin(x*15.0+y*11.0) + 0.35*cos(y*19.0-x*5.0))*0.5;
        let dust = 1.0 - 0.72 * clamp(clouds + 0.15, 0.0, 1.0);
        var z = particle.position.z;
        z += 0.025*sin(x*4.3+y*1.7+0.5+t*0.035)*cos(y*3.1-x*0.8)
            + 0.014*sin(x*7.1-y*4.6+1.3-t*0.021)
            + 0.009*cos(y*8.3+x*2.4-0.6+t*0.027)*sin(x*3.7+y);
        let ax = 0.08*sin(t*0.10); let ay = 0.05*cos(t*0.10); let az = 0.025*sin(t*0.07);
        let y1 = y*cos(ax)-z*sin(ax); let z1 = y*sin(ax)+z*cos(ax);
        let x2 = x*cos(ay)+z1*sin(ay); z = -x*sin(ay)+z1*cos(ay);
        x = x2*cos(az)-y1*sin(az); y = x2*sin(az)+y1*cos(az);
        let depth = y*sin(p.tilt)+z*cos(p.tilt);
        let vertical = y*cos(p.tilt)-z*sin(p.tilt);
        let perspective = 1.0/(1.8-depth*0.4);
        let scale = min(p.width/960.0, p.height/640.0);
        screen = vec2(p.width*0.5+x*perspective*580.0*scale, p.height*0.5+vertical*perspective*580.0*scale);
        brightness = s.a.w * (0.8 + 0.2*sin(t*2.0+s.b.w)) * dust;
        tint = vec3(s.b.x, s.b.y, s.c.z);
        size = select(1.8, 2.8, brightness > 0.9) * scale;
    }
    let corner = corners[vertex];
    let pos = screen + corner * size;
    var out: VertexOut;
    out.position = vec4(pos.x/p.width*2.0-1.0, 1.0-pos.y/p.height*2.0, 0.0, 1.0);
    out.uv = corner;
    out.color = tint/255.0*brightness;
    return out;
}
@fragment fn fs(in: VertexOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    let glow = max(0.0, 1.0-r);
    return vec4(in.color * glow * glow * 0.85, 1.0);
}
